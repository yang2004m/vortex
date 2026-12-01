"""Aggregate the nine schemes: metrics table, HTML gallery, report fragments."""
from __future__ import annotations

import html
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_io as C  # noqa: E402

SCHEMES = ["AuroraAlign", "AuroraAlign-CDG", "AuroraAlign-CSDM", "AuroraAlign-MSP",
           "AuroraAlign-ECPR", "AuroraAlign-HVRG", "AuroraAlign-SP",
           "GeoAurora-VL", "GeoAurora-VL-v2"]


def load(scheme: str, split: str):
    p = C.WORK / "preds" / f"{scheme}_{split}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p)


def metrics_for(scheme: str, gt: Dict[str, np.ndarray]) -> Dict[str, float]:
    out: Dict[str, float] = {"scheme": scheme, "images_scored": 0, "n_pos": 0}
    df = load(scheme, "A")
    if df is None:
        out["status"] = "missing"
        return out
    preds = {}
    for iid, g in df.sort_values("rank").groupby("image_id"):
        preds[str(iid)] = ([tuple(x) for x in g[["x0", "y0", "x1", "y1"]].to_numpy(float)],
                           g["score"].tolist())
    out["images_scored"] = len(preds)
    met = C.localisation_metrics(preds, gt)
    out.update(met)
    out["status"] = "ok"
    return out


def rejection_for(scheme: str) -> Dict[str, float]:
    """Image-level separability of top-1 score (positives vs negatives), AUC style."""
    df = load(scheme, "A")
    imgs = C.load_images("A").set_index("image_id")
    if df is None:
        return {}
    top1 = df.sort_values("rank").groupby("image_id")["image_score"].first()
    y, s = [], []
    for iid, v in top1.items():
        if iid not in imgs.index:
            continue
        y.append(int(imgs.loc[iid, "label"])); s.append(float(v))
    y = np.asarray(y); s = np.asarray(s)
    if len(np.unique(y)) < 2:
        return {}
    try:
        from sklearn.metrics import average_precision_score, roc_auc_score
        return {"image_auc": round(float(roc_auc_score(y, s)), 4),
                "image_ap": round(float(average_precision_score(y, s)), 4)}
    except Exception:
        return {}


def main() -> None:
    out = C.WORK / "results"
    out.mkdir(parents=True, exist_ok=True)
    gt = C.gt_boxes()
    rows = []
    for s in SCHEMES:
        r = metrics_for(s, gt)
        r.update(rejection_for(s))
        rows.append(r)
    df = pd.DataFrame(rows)
    cols = ["scheme", "status", "images_scored", "n_pos_images",
            "recall@1_iou0.3", "recall@5_iou0.3", "recall@1_iou0.5", "recall@5_iou0.5",
            "pointing@1", "pointing@5", "mean_best_iou@5", "image_auc", "image_ap"]
    for c in cols:
        if c not in df:
            df[c] = np.nan
    df = df[cols]
    df.to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    lines = ["| 方案 | 图片数 | R@1 IoU0.3 | R@5 IoU0.3 | R@5 IoU0.5 | Pointing@1 | meanBestIoU@5 | 图级 AUC |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        f = lambda k: ("—" if pd.isna(r.get(k)) else
                       (f"{r[k]:.4f}" if k not in ("images_scored", "n_pos_images") else f"{int(r[k])}"))
        lines.append(f"| {r['scheme']} | {f('images_scored')} | {f('recall@1_iou0.3')} | "
                     f"{f('recall@5_iou0.3')} | {f('recall@5_iou0.5')} | {f('pointing@1')} | "
                     f"{f('mean_best_iou@5')} | {f('image_auc')} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    # ---------------- HTML gallery ----------------
    A = C.load_images("A")
    B = C.load_images("B")
    viz = C.WORK / "viz"
    parts = ["""<!doctype html><meta charset="utf-8">
<title>9 方案预测框对比</title>
<style>
body{background:#0e0f12;color:#ddd;font-family:Segoe UI,Microsoft YaHei,sans-serif;margin:18px}
h1{font-size:20px} h2{font-size:16px;color:#9cd} table{border-collapse:collapse;margin:10px 0}
td,th{border:1px solid #333;padding:4px 8px;font-size:12px}
.card{display:inline-block;background:#171920;border:1px solid #2a2d38;border-radius:8px;
      padding:6px;margin:6px;vertical-align:top}
.card img{display:block;max-width:260px;border-radius:4px}
.cap{font-size:11px;color:#9aa;margin-top:4px;max-width:260px;word-break:break-all}
a{color:#6cf} .ok{color:#7d7} .bad{color:#d77}
</style><h1>9 个实验方案 · 预测框</h1>"""]
    parts.append("<h2>汇总指标（Set A，out-of-fold，354 张）</h2>" +
                 (out / "summary.md").read_text(encoding="utf-8")
                 .replace("|---", "<table><tr><th>方案").replace("|", "</th><th>").replace("\n", "</th></tr>\n"))
    for split, imgs in (("B", B), ("A", A.head(60))):
        parts.append(f"<h2>{'Set B 新图' if split=='B' else 'Set A 示例（前 60 张）'}</h2>")
        for _, r in imgs.iterrows():
            iid = str(r["image_id"])
            cards = []
            for s in SCHEMES:
                p = viz / s / f"{iid}.jpg"
                if p.exists():
                    cards.append(f'<div class="card"><img src="{s}/{iid}.jpg">'
                                 f'<div class="cap">{html.escape(s)}</div></div>')
            if not cards:
                continue
            gt = r.get("gt_x0")
            has = "有 GT 框" if isinstance(gt, float) and np.isfinite(gt) else "无 GT"
            parts.append(f"<div style='margin-top:18px'><b>{html.escape(iid)}</b> "
                         f"<span style='color:#888'>fold={r['outer_fold']} · {has}</span>"
                         f"<br>{''.join(cards)}</div>")
    (viz / "index.html").write_text("\n".join(parts), encoding="utf-8")
    print("HTML", viz / "index.html")


if __name__ == "__main__":
    main()
