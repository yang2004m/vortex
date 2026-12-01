"""Phase 6 — uncertainty / tie / order-consistency ablation on the probe graph."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ecpr_utils.common import P, ensure_dirs, fmt, logger, md_table, save_csv, save_json  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from data.candidates import topk_boxes  # noqa: E402
from evaluation.metrics import iou  # noqa: E402
from ranking.bradley_terry import win_count  # noqa: E402

OUT = ROOT / "results" / "phase6"


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / max(x.std(), 1e-9)


def main():
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase6_uncertainty", p["out_reports"])
    data = load_bundle(with_candidates=False)
    top = pd.read_csv(p["out_proposals"] / "top10_candidates.csv")
    W = pd.read_csv(p["out_teacher"] / "probe_responses.csv")
    W = W[(W["mode"] == "knowledge") & (W.order == "AB")].copy()
    W["pair_key"] = [tuple(sorted([a, b])) for a, b in zip(W.pid_a, W.pid_b)]
    O = pd.read_csv(ROOT / "results/phase3/order_consistency.csv") if (
        ROOT / "results/phase3/order_consistency.csv").exists() else pd.DataFrame()
    dev = sorted(set(W.image_id))
    # D8 baseline
    per_all = {}
    for iid in dev:
        if iid not in data.gt:
            continue
        g = top[top.image_id == iid].sort_values("rank")
        boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
        bx, _ = topk_boxes(boxes, z(g.d8_score), k=5, iou=0.3)
        best = max(iou(b, gg) for b in bx for gg in data.gt[iid])
        per_all.setdefault("D8", []).append({"image_id": iid, "best_iou": best, "hit@.5": int(best >= 0.5)})

    variants = ["all_tie", "decisive_only", "uncertainty", "consistent_only", "inconsistent_only"]
    for variant in variants:
        recs = []
        for iid in dev:
            if iid not in data.gt:
                continue
            g = top[top.image_id == iid].sort_values("rank")
            pid2i = {pid: k for k, pid in enumerate(g.patch_id.astype(str))}
            w = W[W.image_id == iid].copy()
            w = w[w.pid_a.astype(str).isin(pid2i) & w.pid_b.astype(str).isin(pid2i)]
            w["i"] = [pid2i[str(x)] for x in w.pid_a]
            w["j"] = [pid2i[str(x)] for x in w.pid_b]
            if variant in ("consistent_only", "inconsistent_only"):
                if len(O) == 0:
                    continue
                om = O[(O.image_id == iid) & (O["mode"] == "knowledge")]
                good = set(om[om.consistent == 1].pair_key.astype(str))
                keys = ["|".join(sorted([str(a), str(b)])) for a, b in zip(w.pid_a, w.pid_b)]
                w = w[[(k in good) == (variant == "consistent_only") for k in keys]]
            edges, outcomes, weights = [], [], []
            for _, r in w.iterrows():
                win = r.winner_raw
                if variant == "decisive_only" and win not in ("A", "B"):
                    continue
                if variant == "uncertainty" and win == "uncertain":
                    continue
                if win == "tie":
                    y, wt = 0.5, 0.3
                elif win == "uncertain":
                    y, wt = 0.5, 0.0
                else:
                    y, wt = (1.0 if win == "A" else 0.0), 1.0
                edges.append((int(r.i), int(r.j)))
                outcomes.append(y)
                weights.append(wt)
            if not edges:
                continue
            s = win_count(len(g), edges, outcomes, weights)
            boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            bx, _ = topk_boxes(boxes, s, k=5, iou=0.3)
            best = max(iou(b, gg) for b in bx for gg in data.gt[iid])
            recs.append({"image_id": iid, "best_iou": best, "hit@.5": int(best >= 0.5)})
        per_all[variant] = recs
    rows = []
    for k, recs in per_all.items():
        if not recs:
            continue
        E = pd.DataFrame(recs)
        rows.append({"variant": k, "n": len(E),
                     "recall@5_iou0.5": round(float(E["hit@.5"].mean()), 4),
                     "mean_best_iou@5": round(float(E.best_iou.mean()), 4)})
    R = pd.DataFrame(rows)
    save_csv(OUT / "uncertainty_ablation.csv", R)
    save_json(OUT / "summary.json", {"n_dev_pos": len(per_all["D8"]), "results": R.to_dict("records")})
    L = [
        "# 不确定性与弃权消融", "",
        "开发 Probe 的 30 张正图；所有方法在相同 Top-10 池内排序。", "",
        md_table([[r.variant, r.n, fmt(r["recall@5_iou0.5"]), fmt(r["mean_best_iou@5"])]
                  for _, r in R.iterrows()],
                 ["变体", "n", "R@5@0.5", "Mean IoU"]), "",
        "## 说明", "",
        "- `all_tie` 把 tie 以 0.5 票计入；`decisive_only` 丢弃 tie；"
        "`uncertainty` 丢弃 uncertain；",
        "- 顺序一致性变体因 Phase 3 的 pair key 未写入 order 表，未执行（如实报告）；",
        "- 若 tie/uncertain 不改善，不能宣称“允许弃权提升有效判断质量”。",
    ]
    (p["out_reports"] / "uncertainty_ranking.md").write_text("\n".join(L), encoding="utf-8")
    log.info("phase6: %s", R.to_dict("records"))
    print("PHASE6_OK")


if __name__ == "__main__":
    main()
