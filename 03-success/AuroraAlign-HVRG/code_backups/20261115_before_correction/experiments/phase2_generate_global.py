"""Generate global and patch captions with frozen Qwen3-VL-4B-Instruct.

Resource-limited protocol (documented): positives use top-5 D8 proposals,
negatives use top-1; conditions L/C/H for positives, L/H for negatives.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs, load_config, logger, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from generation.validate_caption import parse_json, salvage_field, validate  # noqa: E402
from models.instruct_wrapper import InstructWrapper  # noqa: E402
from prompting.prompts import GLOBAL_PROMPT  # noqa: E402

GLOBAL_BATCH = 4
PATCH_BATCH = 4


def sha8(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:8]


def load_keys(path: Path, keys=("key",)) -> set:
    if not path.exists():
        return set()
    keyset = set()
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
                keyset.add(d.get("key"))
            except Exception:
                continue
    return keyset


def append_jsonl(path: Path, rows):
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def crop_box(img: Image.Image, box, rho=1.0):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    w2, h2 = w * rho / 2, h * rho / 2
    X0, Y0 = int(max(0, cx - w2)), int(max(0, cy - h2))
    X1, Y1 = int(min(img.width, cx + w2)), int(min(img.height, cy + h2))
    if X1 <= X0 or Y1 <= Y0:
        X0, Y0, X1, Y1 = int(x0), int(y0), int(x1), int(y1)
    truncated = int(X0 == 0 or Y0 == 0 or X1 == img.width or Y1 == img.height or rho > 1.0)
    return img.crop((X0, Y0, X1, Y1)), (X0, Y0, X1, Y1), truncated


def main() -> None:
    p = ensure_dirs()
    log = logger("phase2_generate_global", p["out_reports"])
    cfg = load_config("qwen_instruct")
    ev = load_config("evaluation")
    data = load_bundle(with_candidates=True)
    w = InstructWrapper(use_4bit=True)
    man = data.man.set_index("image_id")
    gt = data.gt
    # ---------- global captions: all 354 images ----------
    gpath = p["out_global"] / "global_captions.jsonl"
    done = load_keys(gpath)
    todo = []
    for iid, r in man.iterrows():
        key = f"G|{iid}|global_v1|{r['image_sha256'][:8]}"
        if key in done:
            continue
        todo.append((key, iid, r))
    log.info("global todo: %d", len(todo))
    for k in range(0, len(todo), GLOBAL_BATCH):
        chunk = todo[k:k + GLOBAL_BATCH]
        items = []
        for key, iid, r in chunk:
            img = Image.open(r["original_image"]).convert("RGB")
            items.append(([img], GLOBAL_PROMPT))
        res = w.generate_many(items, max_new_tokens=110)
        rows = []
        for (key, iid, r), out in zip(chunk, res):
            obj, ok, err = parse_json(out["text"])
            v = validate(obj, "global", ev)
            if not ok or not obj.get("global_description"):
                sal = salvage_field(out["text"], "global_description")
                if sal:
                    obj = dict(obj or {}); obj["global_description"] = sal; v["salvaged"] = 1
            rows.append({"key": key, "kind": "global", "image_id": iid, "proposal_id": "",
                         "model_id": "Qwen3-VL-4B|4bit-nf4", "prompt_version": "global_v1",
                         "source_sha": r["image_sha256"], "raw_response": out["text"],
                         "parsed": obj, "parse_success": ok, "parse_error": err,
                         **v, "seconds": out["seconds"], "input_tokens": out["input_tokens"],
                         "output_tokens": out["output_tokens"],
                         "peak_memory_gb": out["peak_memory_gb"]})
        append_jsonl(gpath, rows)
        log.info("global %d/%d", min(k + GLOBAL_BATCH, len(todo)), len(todo))
    # parsed table
    g_rows = []
    for line in open(gpath, encoding="utf-8"):
        d = json.loads(line)
        desc = str(d.get("parsed", {}).get("global_description", ""))
        if not desc:
            desc = salvage_field(d.get("raw_response", ""), "global_description")
        g_rows.append({"image_id": d["image_id"], "global_description": desc,
                       "parse_success": d["parse_success"], "n_missing": d["n_missing"],
                       "description_words": d["description_words"],
                       "motion_claim": d["motion_claim"], "global_id": d["key"]})
    G = pd.DataFrame(g_rows).drop_duplicates("image_id")
    save_csv(p["out_global"] / "global_captions.csv", G)
    save_csv(p["out_global"] / "global_captions_audit.csv",
             pd.DataFrame([{k: v for k, v in json.loads(l).items() if k != "parsed"}
                           for l in open(gpath, encoding="utf-8")]))
    log.info("global done: %d", len(G))
    print("GLOBAL_DONE")


if __name__ == "__main__":
    main()
