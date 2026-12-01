"""Full 354-image teacher labelling for the forced full-CV run.

Knowledge AB on all 18 edges; BA on 25% for order consistency; wrong-knowledge
AB on 25% as a control.  Everything is resumable from JSONL.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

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

OUT = ROOT / "results" / "phase10"
MODES = ["knowledge", "wrong_knowledge"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase10_full_teacher", p["out_reports"])
    data = load_bundle(with_candidates=False)
    man = data.man.set_index("image_id")
    tman = data.tman.set_index("text_id")
    with open(p["out_kb"] / "morphology_criteria.yaml", "r", encoding="utf-8") as fh:
        import yaml
        criteria = yaml.safe_load(fh)
    top = pd.read_csv(p["out_proposals"] / "top10_candidates.csv")
    edges = pd.read_csv(p["out_pairs"] / "edges_P4.csv")
    images = sorted(top.image_id.unique())
    if args.limit:
        images = images[: args.limit]

    def texts_for(iid, wrong=False):
        ids = select_wrong(criteria, iid, 3) if wrong else select_criteria(criteria, iid, 3)
        lines = [f"[{t}] {str(tman.loc[t, 'description'])[:260]}" for t in ids]
        return "\n".join(lines), ids

    cache = set()
    for f in [p["out_teacher"] / "probe_responses.jsonl", p["out_teacher"] / "full_teacher_responses.jsonl"]:
        if f.exists():
            for line in open(f, encoding="utf-8"):
                try:
                    cache.add(json.loads(line)["key"])
                except Exception:
                    pass

    teacher = Qwen4BTeacher.get()
    jobs = []
    for iid in images:
        g = edges[edges.image_id == iid].sort_values("edge_id")
        img = Image.open(man.loc[iid, "original_image"]).convert("RGB")
        for _, r in g.iterrows():
            a = top[(top.image_id == iid) & (top.patch_id == r.pid_i)].iloc[0]
            b = top[(top.image_id == iid) & (top.patch_id == r.pid_j)].iloc[0]
            a_box = [float(a.xmin), float(a.ymin), float(a.xmax), float(a.ymax)]
            b_box = [float(b.xmin), float(b.ymin), float(b.xmax), float(b.ymax)]
            seed = int(hashlib.sha256((iid + str(r.edge_id)).encode()).hexdigest()[:8], 16)
            # knowledge AB on all edges
            txt, ids = texts_for(iid, False)
            prompt = prompt_for("knowledge", txt)
            key = (f"{iid}|{r.pid_i}|{r.pid_j}|knowledge|AB|{teacher.model_id}|"
                   f"env_v2|{','.join(ids)}|{a_box}|{b_box}")
            if key not in cache:
                jobs.append({"key": key, "image_id": iid, "pid_a": r.pid_i, "pid_b": r.pid_j,
                             "box_a": a_box, "box_b": b_box, "mode": "knowledge", "order": "AB",
                             "text_ids": ids, "prompt": prompt, "img": img,
                             "fold": int(r.fold), "label": int(r.label)})
            # BA 25%
            if seed % 4 == 0:
                key = (f"{iid}|{r.pid_i}|{r.pid_j}|knowledge|BA|{teacher.model_id}|"
                       f"env_v2|{','.join(ids)}|{b_box}|{a_box}")
                if key not in cache:
                    jobs.append({"key": key, "image_id": iid, "pid_a": r.pid_j, "pid_b": r.pid_i,
                                 "box_a": b_box, "box_b": a_box, "mode": "knowledge", "order": "BA",
                                 "text_ids": ids, "prompt": prompt, "img": img,
                                 "fold": int(r.fold), "label": int(r.label)})
            # wrong knowledge AB 25%
            if seed % 4 == 0:
                txtw, idsw = texts_for(iid, True)
                pw = prompt_for("wrong_knowledge", txtw)
                key = (f"{iid}|{r.pid_i}|{r.pid_j}|wrong_knowledge|AB|{teacher.model_id}|"
                       f"env_v2|{','.join(idsw)}|{a_box}|{b_box}")
                if key not in cache:
                    jobs.append({"key": key, "image_id": iid, "pid_a": r.pid_i, "pid_b": r.pid_j,
                                 "box_a": a_box, "box_b": b_box, "mode": "wrong_knowledge",
                                 "order": "AB", "text_ids": idsw, "prompt": pw, "img": img,
                                 "fold": int(r.fold), "label": int(r.label)})
    log.info("full jobs: %d (cached %d)", len(jobs), len(cache))
    out = p["out_teacher"] / "full_teacher_responses.jsonl"
    B = 8
    t0 = time.time()
    with open(out, "a", encoding="utf-8") as fh:
        for k in range(0, len(jobs), B):
            chunk = jobs[k:k + B]
            items = [(j["img"].crop((int(j["box_a"][0]), int(j["box_a"][1]), int(j["box_a"][2]), int(j["box_a"][3]))),
                      j["img"].crop((int(j["box_b"][0]), int(j["box_b"][1]), int(j["box_b"][2]), int(j["box_b"][3]))),
                      j["prompt"]) for j in chunk]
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
            if (k // B) % 20 == 0:
                log.info("full teacher %d/%d (%.1f min)", min(k + B, len(jobs)), len(jobs),
                         (time.time() - t0) / 60)
    rows = []
    for line in open(out, encoding="utf-8"):
        d = json.loads(line)
        rows.append({"key": d["key"], "image_id": d["image_id"], "fold": d["fold"],
                     "label": d["label"], "pid_a": d["pid_a"], "pid_b": d["pid_b"],
                     "mode": d["mode"], "order": d["order"],
                     "winner": d["parsed"].get("winner", ""),
                     "parse_success": d["parse_success"],
                     "seconds": d["seconds"], "input_tokens": d["input_tokens"],
                     "output_tokens": d["output_tokens"]})
    W = pd.DataFrame(rows)
    save_csv(p["out_teacher"] / "full_teacher_responses.csv", W)
    summary = {"n": len(W), "images": int(W.image_id.nunique()),
               "parse_rate": round(float(W.parse_success.mean()), 4),
               "seconds": round(float(W.seconds.sum()), 1),
               "modes": W.groupby("mode").size().to_dict()}
    save_json(OUT / "summary.json", summary)
    L = [
        "# 全量 4B 教师标注（354 图）", "",
        md_table([[k, v] for k, v in summary.items()], ["项目", "值"]), "",
        "说明：知识条件 AB 覆盖全部 18 边；BA 25%、wrong-knowledge 25% 为顺序/文本对照。"
        "这是用户明确要求“强制跑全量”的探索性运行，不改变原 Gate 1/2 的失败结论。",
    ]
    (p["out_reports"] / "teacher_probe_full.md").write_text("\n".join(L), encoding="utf-8")
    log.info("full teacher done: %s", summary)
    print("PHASE10_OK")


if __name__ == "__main__":
    main()
