"""Phase 5 — graph ranking on the development probe (Gate 1 diagnostic)."""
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
from ranking.bradley_terry import edge_arrays, fit_bt, win_count  # noqa: E402

OUT = ROOT / "results" / "phase5"


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / max(x.std(), 1e-9)


def main():
    p = ensure_dirs()
    OUT.mkdir(parents=True, exist_ok=True)
    log = logger("phase5_graph", p["out_reports"])
    data = load_bundle(with_candidates=False)
    gt = data.gt
    top = pd.read_csv(p["out_proposals"] / "top10_candidates.csv")
    W = pd.read_csv(p["out_teacher"] / "probe_responses.csv")
    W = W[(W["mode"] == "knowledge") & (W.order == "AB")].copy()
    def phys(win, order):
        if win not in ("A", "B"):
            return win
        if order == "AB":
            return win
        return "B" if win == "A" else "A"
    W["physical_winner"] = [phys(w, o) for w, o in zip(W.winner_raw, W.order)]
    # dev images only
    dev = sorted(set(W.image_id))
    rows, per = [], []

    def evaluate(scores_by_img):
        out = []
        for iid in dev:
            if iid not in gt:
                continue
            g = top[top.image_id == iid].sort_values("rank")
            if len(g) == 0:
                continue
            s = np.asarray(scores_by_img[iid], float)
            boxes = g[["xmin", "ymin", "xmax", "ymax"]].to_numpy(float)
            bx, sc = topk_boxes(boxes, s, k=5, iou=0.3)
            best = max(iou(b, gg) for b in bx for gg in gt[iid])
            out.append({"image_id": iid, "best_iou": best, "hit@.5": int(best >= 0.5)})
        return pd.DataFrame(out)

    for mu in [0.0, 0.1, 1.0, 10.0]:
        for weight_mode in ["standard", "uncertainty"]:
            scores = {}
            for iid in dev:
                g = top[top.image_id == iid].sort_values("rank")
                d8 = g.d8_score.to_numpy(float)
                d8z = z(d8)
                w = W[W.image_id == iid].copy()
                # map proposal pid -> local rank index
                pid2i = {pid: k for k, pid in enumerate(g.patch_id.astype(str))}
                w = w[w.pid_a.astype(str).isin(pid2i) & w.pid_b.astype(str).isin(pid2i)]
                w["i"] = [pid2i[str(x)] for x in w.pid_a]
                w["j"] = [pid2i[str(x)] for x in w.pid_b]
                edges, outcomes, weights = edge_arrays(w)
                if weight_mode == "standard":
                    weights = [1.0 if y != 0.5 else 0.3 for y in outcomes]
                if len(edges) < 2:
                    scores[iid] = d8z
                    continue
                bt = fit_bt(len(g), edges, outcomes, weights, anchor=d8z, mu=mu)
                scores[iid] = bt
            E = evaluate(scores)
            rows.append({"method": "BT", "mu": mu, "weights": weight_mode,
                         "n": len(E), "recall@5_iou0.5": round(float(E["hit@.5"].mean()), 4),
                         "mean_best_iou@5": round(float(E.best_iou.mean()), 4)})
            for lam in [0.25, 0.5, 1.0]:
                sc2 = {}
                for iid in dev:
                    g = top[top.image_id == iid].sort_values("rank")
                    sc2[iid] = scores[iid] + lam * z(g.d8_score.to_numpy(float))
                E = evaluate(sc2)
                rows.append({"method": "BT+D8", "mu": mu, "lam": lam, "weights": weight_mode,
                             "n": len(E), "recall@5_iou0.5": round(float(E["hit@.5"].mean()), 4),
                             "mean_best_iou@5": round(float(E.best_iou.mean()), 4)})
            # pure win count
            scw = {}
            for iid in dev:
                g = top[top.image_id == iid].sort_values("rank")
                pid2i = {pid: k for k, pid in enumerate(g.patch_id.astype(str))}
                w = W[W.image_id == iid].copy()
                w = w[w.pid_a.astype(str).isin(pid2i) & w.pid_b.astype(str).isin(pid2i)]
                w["i"] = [pid2i[str(x)] for x in w.pid_a]
                w["j"] = [pid2i[str(x)] for x in w.pid_b]
                edges, outcomes, weights = edge_arrays(w)
                scw[iid] = win_count(len(g), edges, outcomes, weights)
            E = evaluate(scw)
            rows.append({"method": "win_count", "mu": np.nan, "weights": weight_mode,
                         "n": len(E), "recall@5_iou0.5": round(float(E["hit@.5"].mean()), 4),
                         "mean_best_iou@5": round(float(E.best_iou.mean()), 4)})
    # D8 baseline
    scd = {}
    for iid in dev:
        g = top[top.image_id == iid].sort_values("rank")
        scd[iid] = z(g.d8_score.to_numpy(float))
    E = evaluate(scd)
    rows.append({"method": "D8", "mu": np.nan, "weights": "none", "n": len(E),
                 "recall@5_iou0.5": round(float(E["hit@.5"].mean()), 4),
                 "mean_best_iou@5": round(float(E.best_iou.mean()), 4)})
    R = pd.DataFrame(rows).sort_values("recall@5_iou0.5", ascending=False)
    save_csv(OUT / "graph_ranking_results.csv", R)
    save_json(OUT / "summary.json", {"n_dev_pos": int(E.shape[0]), "results": R.to_dict("records")})
    L = [
        "# 稀疏图排序（开发 Probe）", "",
        "只在 60 张开发图像的 Top-10 候选上运行；正图用人工框 IoU 评估。"
        "Gate 1 未通过，因此**没有**扩展到 354 图全量。", "",
        md_table([[r.method, r.mu, getattr(r, "lam", np.nan), r.weights, r.n,
                   fmt(r["recall@5_iou0.5"]), fmt(r["mean_best_iou@5"])]
                  for _, r in R.drop_duplicates("method").iterrows()],
                 ["方法", "mu", "lam", "权重", "n", "R@5@0.5", "Mean IoU"]), "",
        f"D8 在相同 Top-10 池内 R@5@0.5 = "
        f"{fmt(R[R.method == 'D8']['recall@5_iou0.5'].iloc[0])}；"
        "若 BT 不优于 D8，则图排序没有提供额外定位能力。", "",
        "## 产物", "",
        "`results/phase5/graph_ranking_results.csv`。",
    ]
    (p["out_reports"] / "graph_ranking_results.md").write_text("\n".join(L), encoding="utf-8")
    log.info("phase5 done: %s", R.head(5).to_dict("records"))
    print("PHASE5_OK")


if __name__ == "__main__":
    main()
