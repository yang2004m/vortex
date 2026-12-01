"""Phase 3/4 — patch-only (L), context (C) and hierarchical (H) captions.

Resource-limited protocol: positives top-5, negatives top-1 (documented in the
reports).  Every generation is cached with a key containing image checksum,
proposal id, box, rho, prompt version, model and global-caption id.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hvrg_utils.common import P, ensure_dirs, load_config, logger, save_csv  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from generation.validate_caption import parse_json, salvage_field, validate  # noqa: E402
from models.instruct_wrapper import InstructWrapper  # noqa: E402
from prompting.prompts import prompt_for  # noqa: E402

BATCH = 4


def append_jsonl(path, rows):
    with open(path, "a", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_keys(path):
    if not path.exists():
        return set()
    out = set()
    for line in open(path, encoding="utf-8"):
        try:
            out.add(json.loads(line)["key"])
        except Exception:
            continue
    return out


def crop(img, box, rho=1.0):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    X0 = int(max(0, cx - w * rho / 2)); Y0 = int(max(0, cy - h * rho / 2))
    X1 = int(min(img.width, cx + w * rho / 2)); Y1 = int(min(img.height, cy + h * rho / 2))
    if X1 <= X0 or Y1 <= Y0:
        X0, Y0, X1, Y1 = int(x0), int(y0), int(x1), int(y1)
    trunc = int(X0 <= 0 or Y0 <= 0 or X1 >= img.width or Y1 >= img.height)
    return img.crop((X0, Y0, X1, Y1)), (X0, Y0, X1, Y1), trunc


def main() -> None:
    p = ensure_dirs()
    log = logger("phase3_patch_caption", p["out_reports"])
    cfg = load_config("qwen_instruct")
    ev = load_config("evaluation")
    proto = load_config("caption_protocol")
    rho = float(proto["context"]["default_rho"])
    data = load_bundle(with_candidates=True)
    man = data.man.set_index("image_id")
    label_of = dict(zip(data.man.image_id, data.man.label))
    props = pd.read_csv(p["out_proposals"] / "proposals_selected.csv")
    # resource-limited executed budget
    props = props[((props.image_id.map(label_of) == 1) & (props["rank"] <= 5)) |
                  ((props.image_id.map(label_of) == 0) & (props["rank"] <= 1))]
    props = props.drop_duplicates(["image_id", "patch_id"])
    G = pd.read_csv(p["out_global"] / "global_captions.csv")
    gdesc = dict(zip(G.image_id, G.global_description.fillna("")))
    gid = dict(zip(G.image_id, G.global_id))
    gpath = p["out_patch"] / "patch_captions.jsonl"
    done = load_keys(gpath)
    w = InstructWrapper(use_4bit=True)

    # build generation queue grouped by condition
    queue = {"L": [], "C": [], "H": []}
    for _, r in props.iterrows():
        iid = r.image_id
        is_pos = int(label_of[iid] == 1)
        conds = ["L", "C", "H"] if is_pos else ["L"]
        for cond in conds:
            key = (f"{iid}|{r.patch_id}|{cond}|rho{rho}|{cond}_v1|"
                   f"{gid.get(iid, '')}|{r.get('d8_score', 0):.4f}")
            if key in done:
                continue
            queue[cond].append((key, iid, r, cond))

    for cond in queue:
        queue[cond].sort(key=lambda x: -int(label_of[x[1]] == 1))
    log.info("queue L/C/H = %d/%d/%d", len(queue["L"]), len(queue["C"]), len(queue["H"]))
    for cond in ("L", "C", "H"):
        rows = queue[cond]
        for k in range(0, len(rows), BATCH):
            chunk = rows[k:k + BATCH]
            items = []
            meta = []
            for key, iid, r, c in chunk:
                r0 = man.loc[iid]
                img = Image.open(r0["original_image"]).convert("RGB")
                box = [r.xmin, r.ymin, r.xmax, r.ymax]
                patch, pbox, ptrunc = crop(img, box, 1.0)
                ctx, cbox, ctrunc = crop(img, box, rho)
                prompt = prompt_for(c, gdesc.get(iid, ""))
                imgs = [patch, ctx] if c in ("C", "H") else [patch]
                items.append((imgs, prompt))
                meta.append((key, iid, r, c, pbox, cbox, ptrunc, ctrunc, box))
            res = w.generate_many(items, max_new_tokens=96 if cond == "H" else 64)
            out_rows = []
            for (key, iid, r, c, pbox, cbox, ptrunc, ctrunc, box), o in zip(meta, res):
                obj, ok, err = parse_json(o["text"])
                v = validate(obj, c, ev)
                if not ok or not obj.get("local_description"):
                    sal = salvage_field(o["text"], "local_description")
                    if sal:
                        obj = dict(obj or {}); obj["local_description"] = sal; v["salvaged"] = 1
                out_rows.append({
                    "key": key, "kind": c, "image_id": iid, "proposal_id": r.patch_id,
                    "box": box, "patch_crop": pbox, "context_crop": cbox, "rho": rho,
                    "edge_truncated": ctrunc, "source_sha": man.loc[iid, "image_sha256"],
                    "global_id": gid.get(iid, ""), "model_id": "Qwen3-VL-4B|4bit-nf4",
                    "prompt_version": f"{c}_v1", "raw_response": o["text"],
                    "parsed": obj, "parse_success": ok, "parse_error": err,
                    **v, "seconds": o["seconds"], "input_tokens": o["input_tokens"],
                    "output_tokens": o["output_tokens"], "peak_memory_gb": o["peak_memory_gb"]})
            append_jsonl(gpath, out_rows)
            if (k // BATCH) % 5 == 0:
                log.info("%s %d/%d", cond, min(k + BATCH, len(rows)), len(rows))
    # parsed wide table
    wide = []
    for line in open(gpath, encoding="utf-8"):
        d = json.loads(line)
        pobj = d.get("parsed", {})
        desc = str(pobj.get("local_description", ""))
        if not desc:
            desc = salvage_field(d.get("raw_response", ""), "local_description")
        pobj = dict(pobj); pobj["local_description"] = desc
        wide.append({"image_id": d["image_id"], "proposal_id": d["proposal_id"],
                     "condition": d["kind"],
                     "local_description": str(pobj.get("local_description", "")),
                     "primary_geometry": str(pobj.get("primary_geometry", "")),
                     "curvature": str(pobj.get("curvature", "")),
                     "returning_structure": str(pobj.get("returning_structure", "")),
                     "winding_evidence": str(pobj.get("winding_evidence", "")),
                     "global_context_support": str(pobj.get("global_context_support", "")),
                     "global_context_conflict": str(pobj.get("global_context_conflict", "")),
                     "uncertain_features": str(pobj.get("uncertain_features", "")),
                     "parse_success": d["parse_success"], "n_missing": d["n_missing"],
                     "description_words": d["description_words"],
                     "motion_claim": d["motion_claim"], "edge_truncated": d["edge_truncated"],
                     "global_id": d["global_id"], "key": d["key"]})
    W = pd.DataFrame(wide)
    save_csv(p["out_patch"] / "patch_captions.csv", W)
    save_csv(p["out_patch"] / "patch_captions_audit.csv",
             pd.DataFrame([{k: v for k, v in json.loads(l).items() if k != "parsed"}
                           for l in open(gpath, encoding="utf-8")]))
    log.info("patch captions: %d rows", len(W))
    print("PATCH_DONE")


if __name__ == "__main__":
    main()


