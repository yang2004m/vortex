"""Phase 2 — 4B pairwise probe on development images (no test folds)."""
from __future__ import annotations

import argparse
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

from ecpr_utils.common import P, ensure_dirs, fmt, load_config, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from models.qwen4b_teacher import Qwen4BTeacher  # noqa: E402
from pairs.knowledge import select_criteria, select_wrong  # noqa: E402
from prompts.pair_parser import parse_response  # noqa: E402
from prompts.teacher_prompts import prompt_for  # noqa: E402

OUT = ROOT / "results" / "phase2"
MODES = ["neutral", "evidence", "knowledge", "wrong_knowledge", "direct"]
SWAP_MODES = ["neutral", "evidence", "knowledge"]


def crop(img, box):
    return img.crop((int(box[0]), int(box[1]), int(box[2]), int(box[3])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--edges", type=int, default=12)
    args = ap.parse_args()
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase2_teacher_probe", p["out_reports"])
    cfg = load_config("environment")["pairs"]
    data = load_bundle(with_candidates=False)
    man = data.man.set_index("image_id")
    tman = data.tman.set_index("text_id")
    with open(p["out_kb"] / "morphology_criteria.yaml", "r", encoding="utf-8") as fh:
        import yaml
        criteria = yaml.safe_load(fh)
    top = pd.read_csv(p["out_proposals"] / "top10_candidates.csv")
    edges = pd.read_csv(p["out_pairs"] / "edges_P4.csv")
    # development images: folds 1-4, 30 pos + 30 neg
    label = dict(zip(data.man.image_id, data.man.label))
    dev = [i for i in top.image_id.unique() if man.loc[i, "outer_fold"] != 0]
    rng = np.random.default_rng(20261115)
    pos = [i for i in dev if label[i] == 1]
    neg = [i for i in dev if label[i] == 0]
    images = list(rng.choice(pos, 30, replace=False)) + list(rng.choice(neg, 30, replace=False))
    if args.limit:
        images = images[: args.limit]
    edges = edges[edges.image_id.isin(images)].sort_values(["image_id", "edge_id"])
    edges = edges.groupby("image_id").head(args.edges)
    log.info("probe: %d images, %d pairs, modes %s", len(images), len(edges), MODES)

    # criteria text per image
    def texts_for(iid, wrong=False):
        ids = select_wrong(criteria, iid, 3) if wrong else select_criteria(criteria, iid, 3)
        lines = [f"[{t}] {str(tman.loc[t, 'description'])[:260]}" for t in ids]
        return "\n".join(lines), ids

    teacher = Qwen4BTeacher.get()
    out_jsonl = p["out_teacher"] / "probe_responses.jsonl"
    done = set()
    if out_jsonl.exists():
        for line in open(out_jsonl, encoding="utf-8"):
            try:
                d = json.loads(line)
                done.add(d["key"])
            except Exception:
                continue
    # build jobs
    jobs = []
    for iid in images:
        g = edges[edges.image_id == iid]
        img = Image.open(man.loc[iid, "original_image"]).convert("RGB")
        for _, r in g.iterrows():
            a_row = top[(top.image_id == iid) & (top.patch_id == r.pid_i)].iloc[0]
            b_row = top[(top.image_id == iid) & (top.patch_id == r.pid_j)].iloc[0]
            a_box = [a_row.xmin, a_row.ymin, a_row.xmax, a_row.ymax]
            b_box = [b_row.xmin, b_row.ymin, b_row.xmax, b_row.ymax]
            for mode in MODES:
                wrong = mode == "wrong_knowledge"
                txt, ids = texts_for(iid, wrong)
                prompt = prompt_for(mode, txt)
                key = (f"{iid}|{r.pid_i}|{r.pid_j}|{mode}|AB|{teacher.model_id}|"
                       f"env_v2|{','.join(ids)}|{a_box}|{b_box}")
                if key in done:
                    continue
                jobs.append({"key": key, "image_id": iid, "pid_a": r.pid_i, "pid_b": r.pid_j,
                             "box_a": a_box, "box_b": b_box, "mode": mode, "order": "AB",
                             "text_ids": ids, "prompt": prompt, "img": img,
                             "fold": int(r.fold), "label": int(label[iid])})
            # swap subset (deterministic 25%)
            if (int(r.edge_id) * 977 + int(hashlib.sha256(iid.encode()).hexdigest()[:6], 16)) % 4 == 0:
                for mode in SWAP_MODES:
                    txt, ids = texts_for(iid, False)
                    prompt = prompt_for(mode, txt)
                    key = (f"{iid}|{r.pid_i}|{r.pid_j}|{mode}|BA|{teacher.model_id}|"
                           f"env_v2|{','.join(ids)}|{b_box}|{a_box}")
                    if key in done:
                        continue
                    jobs.append({"key": key, "image_id": iid, "pid_a": r.pid_j, "pid_b": r.pid_i,
                                 "box_a": b_box, "box_b": a_box, "mode": mode, "order": "BA",
                                 "text_ids": ids, "prompt": prompt, "img": img,
                                 "fold": int(r.fold), "label": int(label[iid])})
    log.info("jobs: %d (cached %d)", len(jobs), len(done))
    B = 8
    t0 = time.time()
    with open(out_jsonl, "a", encoding="utf-8") as fh:
        for k in range(0, len(jobs), B):
            chunk = jobs[k:k + B]
            items = [(crop(j["img"], j["box_a"]), crop(j["img"], j["box_b"]), j["prompt"])
                     for j in chunk]
            outs = teacher.compare_batch(items)
            for j, o in zip(chunk, outs):
                obj, ok, err = parse_response(o["text"])
                fh.write(json.dumps({
                    "key": j["key"], "image_id": j["image_id"], "fold": j["fold"],
                    "label": j["label"], "pid_a": j["pid_a"], "pid_b": j["pid_b"],
                    "box_a": j["box_a"], "box_b": j["box_b"], "mode": j["mode"],
                    "order": j["order"], "text_ids": j["text_ids"],
                    "raw_response": o["text"], "parsed": obj, "parse_success": ok,
                    "parse_error": err, "seconds": o["seconds"],
                    "input_tokens": o["input_tokens"], "output_tokens": o["output_tokens"],
                    "peak_memory_gb": o["peak_memory_gb"]}, ensure_ascii=False) + "\n")
            fh.flush()
            if (k // B) % 10 == 0:
                log.info("teacher %d/%d (%.1f min)", min(k + B, len(jobs)), len(jobs),
                         (time.time() - t0) / 60)
    # wide table
    rows = []
    for line in open(out_jsonl, encoding="utf-8"):
        d = json.loads(line)
        rows.append({**{k: d[k] for k in ["key", "image_id", "fold", "label", "pid_a",
                                          "pid_b", "mode", "order", "parse_success",
                                          "seconds", "input_tokens", "output_tokens"]},
                     "winner_raw": d["parsed"].get("winner", ""),
                     "evidence_type": d["parsed"].get("evidence_type", ""),
                     "visibility": d["parsed"].get("visibility", ""),
                     "raw_response": d["raw_response"]})
    W = pd.DataFrame(rows)
    save_csv(p["out_teacher"] / "probe_responses.csv", W)
    summary = {"n_jobs": len(W), "parse_rate": round(float(W.parse_success.mean()), 4),
               "seconds": round(float(W.seconds.sum()), 1),
               "modes": W.groupby("mode").size().to_dict()}
    save_json(OUT / "probe_summary.json", summary)
    L = [
        "# 4B 成对判断 Probe", "",
        md_table([["开发图像", W.image_id.nunique()], ["比较调用", len(W)],
                  ["JSON 解析率", fmt(W.parse_success.mean())],
                  ["总耗时(s)", fmt(W.seconds.sum(), 1)],
                  ["Tie 率", fmt((W.winner_raw == "tie").mean())],
                  ["Uncertain 率", fmt((W.winner_raw == "uncertain").mean())]],
                 ["项目", "值"]), "",
        "模式：neutral/evidence/knowledge/wrong_knowledge/direct；"
        "部分 pair 执行 A/B 交换，交换记录在 `order=BA`。", "",
        "**注意**：本表只报告格式与调用成本；IoU 偏好准确率在 Phase 3 分析。",
    ]
    (p["out_reports"] / "teacher_pairwise_probe.md").write_text("\n".join(L), encoding="utf-8")
    log.info("probe done: %s", summary)
    print("PHASE2_OK")


if __name__ == "__main__":
    main()

