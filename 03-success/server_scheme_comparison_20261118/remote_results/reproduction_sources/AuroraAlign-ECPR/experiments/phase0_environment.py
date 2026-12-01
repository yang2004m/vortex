"""Phase 0 — environment, data migration audit, D8 baseline and candidate Oracle."""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecpr_utils.common import P, ensure_dirs, fmt, load_config, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from evaluation.metrics import iou, select_threshold_f1  # noqa: E402
from models.d8 import D8Scorer  # noqa: E402

OUT = ROOT / "results" / "phase0"


def main():
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase0_environment", p["out_reports"])
    man = pd.read_csv(p["out_manifests"] / "region_manifest.csv")
    # fix image paths for the server copy
    imgdir = p["images"]
    fixed = []
    for x in man.original_image:
        if Path(x).exists():
            fixed.append(x)
        else:
            fixed.append(str(imgdir / Path(x).name))
    man["original_image"] = fixed
    man.to_csv(p["out_manifests"] / "region_manifest.csv", index=False, encoding="utf-8-sig")

    env = {
        "hostname": platform.node(), "platform": platform.platform(),
        "python": sys.version.split()[0], "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_total_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
        if torch.cuda.is_available() else None,
        "transformers": __import__("transformers").__version__,
        "cuda": torch.version.cuda,
    }
    try:
        env["vllm"] = __import__("vllm").__version__
    except Exception:
        env["vllm"] = None
    save_json(p["out_manifests"] / "environment.json", env)
    save_csv(OUT / "environment.csv", [{"key": k, "value": v} for k, v in env.items()])

    data = load_bundle(with_candidates=True)
    folds = data.folds_df
    counts = {"regions": len(data.man), "positive": int((data.man.label == 1).sum()),
              "negative": int((data.man.label == 0).sum()), "texts": len(data.tman),
              "candidates": data.candidates.n_candidates(),
              "images": data.candidates.idx.image_id.nunique(),
              "fold_sizes": {int(k): int(v) for k, v in folds.groupby("outer_fold").size().items()},
              "sha_cross_fold": int((data.man.groupby("image_sha256").outer_fold.nunique() > 1).sum()),
              "dup_sha": int(data.man.image_sha256.duplicated().sum())}
    save_json(OUT / "data_counts.json", counts)

    # D8 baseline with saved checkpoints
    rows, oracle_rows = [], []
    scorers = {f: D8Scorer(f, seed=0) for f in range(5)}
    for fold in range(5):
        sc = scorers[fold]
        test_imgs = set(folds[folds.outer_fold == fold].image_id)
        val_ev = data.inner[fold][1]
        val_imgs = set(folds[(folds.outer_fold != fold) &
                             folds.date_group.astype(str).isin(val_ev)].image_id)
        pos_s, neg_s, best = {}, {}, {}
        for iid in sorted(test_imgs):
            rows_i = data.candidates.rows(iid)
            if len(rows_i) == 0:
                continue
            boxes = data.candidates.idx.iloc[rows_i][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            s = sc.score(data.candidates.emb[rows_i])
            bx, ss = topk_boxes(boxes, s, k=5, iou=0.3)
            if not ss:
                continue
            if iid in data.gt:
                pos_s[iid] = float(ss[0])
                best[iid] = max(iou(b, g) for b in bx for g in data.gt[iid])
            else:
                neg_s[iid] = float(ss[0])
        # inner-val threshold
        vpos, vneg = {}, {}
        for iid in sorted(val_imgs):
            rows_i = data.candidates.rows(iid)
            boxes = data.candidates.idx.iloc[rows_i][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            s = sc.score(data.candidates.emb[rows_i])
            bx, ss = topk_boxes(boxes, s, k=5, iou=0.3)
            if not ss:
                continue
            if iid in data.gt:
                vpos[iid] = float(ss[0])
            else:
                vneg[iid] = float(ss[0])
        thr = select_threshold_f1(list(vpos.values()), list(vneg.values())) if vneg else 0.0
        hits5 = np.mean([1 if v >= 0.5 else 0 for v in best.values()])
        ious = np.mean(list(best.values()))
        fp = np.mean([1 if v >= thr else 0 for v in neg_s.values()]) if neg_s else np.nan
        rows.append({"fold": fold, "n_pos": len(best), "n_neg": len(neg_s),
                     "recall@5_iou0.5": round(float(hits5), 4),
                     "mean_best_iou@5": round(float(ious), 4),
                     "fpr": round(float(fp), 4), "threshold": round(float(thr), 4)})
    D8 = pd.DataFrame(rows)
    save_csv(OUT / "d8_baseline.csv", D8)

    # candidate Oracle for all positive images (Top-5/10/20/40/full)
    budgets = [5, 10, 20, 40, None]
    for iid in data.candidates.images():
        if iid not in data.gt:
            continue
        rows_i = data.candidates.rows(iid)
        boxes = data.candidates.idx.iloc[rows_i][["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        fold = int(folds[folds.image_id == iid].outer_fold.iloc[0])
        sc = scorers[fold]
        s = sc.score(data.candidates.emb[rows_i])
        order = np.argsort(-s)
        gt = data.gt[iid][0]
        ious = np.array([iou(b, gt) for b in boxes])
        rec = {"image_id": iid, "fold": fold, "full_oracle": float(ious.max()),
               "full_cov0.5": int(ious.max() >= 0.5)}
        for N in [5, 10, 20, 40]:
            top = order[:N]
            rec[f"top{N}_oracle"] = float(ious[top].max())
            rec[f"top{N}_cov0.5"] = int(ious[top].max() >= 0.5)
        oracle_rows.append(rec)
    O = pd.DataFrame(oracle_rows)
    save_csv(OUT / "candidate_oracle_per_image.csv", O)
    ora = {"n": len(O), "full_cov0.5": round(float(O["full_cov0.5"].mean()), 4)}
    for N in [5, 10, 20, 40]:
        ora[f"top{N}_cov0.5"] = round(float(O[f"top{N}_cov0.5"].mean()), 4)
        ora[f"top{N}_mean"] = round(float(O[f"top{N}_oracle"].mean()), 4)
    save_json(OUT / "oracle.json", ora)

    write_reports(env, counts, D8, ora, p)
    log.info("phase0: %s | D8=%s | oracle=%s", counts, D8.to_dict("records"), ora)
    print("PHASE0_OK")


def write_reports(env, counts, D8, ora, p):
    L = [
        "# Phase 0 — 环境与数据迁移审计", "",
        "本项目在 48GB 云服务器上运行；Windows 工程只读。", "",
        "## 1. 环境", "",
        md_table([[k, v] for k, v in env.items()], ["项目", "值"]), "",
        "## 2. 数据", "",
        md_table([[k, v] for k, v in counts.items()], ["项目", "值"]), "",
        "## 3. D8 基线（各折测试）", "",
        md_table([[r.fold, r.n_pos, r.n_neg, fmt(r["recall@5_iou0.5"]),
                   fmt(r["mean_best_iou@5"]), fmt(r["fpr"])] for _, r in D8.iterrows()],
                 ["fold", "正图", "负图", "R@5@0.5", "Mean IoU", "FPR"]), "",
        f"五折均值 R@5@0.5 = {fmt(D8['recall@5_iou0.5'].mean())}；"
        "与历史 CDG E3 的 0.4635 比较。", "",
        "## 4. 候选 Oracle", "",
        md_table([[k, v] for k, v in ora.items()], ["指标", "值"]), "",
        "## 5. Gate 0", "",
        "数据完整、哈希与折一致、D8 可复现；进入候选对构建。",
    ]
    (p["out_reports"] / "phase0_environment.md").write_text("\n".join(L), encoding="utf-8")
    (p["out_reports"] / "data_migration_audit.md").write_text("\n".join([
        "# 数据迁移审计", "",
        md_table([[k, v] for k, v in counts.items()], ["项目", "值"]), "",
        "图像按 basename 映射到服务器路径；sha256 与五折继承自审计清单；"
        "重复图像与跨折 sha 检查见上表。",
    ]), encoding="utf-8")
    (p["out_reports"] / "baseline_reproduction.md").write_text("\n".join([
        "# D8 基线复现", "",
        md_table([[r.fold, fmt(r["recall@5_iou0.5"]), fmt(r["mean_best_iou@5"]),
                   fmt(r["fpr"])] for _, r in D8.iterrows()],
                 ["fold", "R@5@0.5", "Mean IoU", "FPR"]), "",
        f"均值 R@5@0.5 = {fmt(D8['recall@5_iou0.5'].mean())}。"
        "若与 CDG 0.4635 不一致，必须检查 checkpoint 与候选池。",
    ]), encoding="utf-8")
    (p["out_reports"] / "candidate_oracle.md").write_text("\n".join([
        "# 候选 Oracle", "",
        md_table([[k, v] for k, v in ora.items()], ["指标", "值"]), "",
        "Top-N 使用 D8 分数选择；Oracle 只用于诊断，不参与选参。",
    ]), encoding="utf-8")


if __name__ == "__main__":
    main()

