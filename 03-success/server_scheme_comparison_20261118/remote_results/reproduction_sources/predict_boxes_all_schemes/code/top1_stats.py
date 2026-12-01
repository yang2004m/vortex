"""Top-1 only statistics: how good is the single highest-scoring box per scheme."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_io as C  # noqa: E402

SCHEMES = ["AuroraAlign", "AuroraAlign-CDG", "AuroraAlign-CSDM", "AuroraAlign-MSP",
           "AuroraAlign-ECPR", "AuroraAlign-HVRG", "AuroraAlign-SP",
           "GeoAurora-VL", "GeoAurora-VL-v2"]


def main() -> None:
    gt = C.gt_boxes()
    imgs = C.load_images("A").set_index("image_id")
    rows = []
    for s in SCHEMES:
        df = pd.read_csv(C.WORK / "preds" / f"{s}_A.csv")
        t1 = df[df["rank"] == 1].set_index("image_id")
        ious, hit3, hit5 = [], [], []
        pos = [i for i in t1.index if i in gt]
        for i in pos:
            b = t1.loc[i, ["x0", "y0", "x1", "y1"]].to_numpy(float)
            v = C.iou(b, gt[i])
            ious.append(v); hit3.append(v >= 0.3); hit5.append(v >= 0.5)
        neg = [i for i in t1.index if i in imgs.index and imgs.loc[i, "label"] == 0]
        rows.append({"scheme": s,
                     "R@1@0.3": round(float(np.mean(hit3)), 4),
                     "R@1@0.5": round(float(np.mean(hit5)), 4),
                     "top1_meanIoU": round(float(np.mean(ious)), 4),
                     "top1_medianIoU": round(float(np.median(ious)), 4),
                     "top1_score_pos": round(float(t1.loc[pos, "score"].mean()), 3),
                     "top1_score_neg": round(float(t1.loc[neg, "score"].mean()), 3)})
    df = pd.DataFrame(rows)
    out = C.WORK / "results"
    df.to_csv(out / "top1_stats.csv", index=False, encoding="utf-8-sig")
    md = ["| 方案 | 最高分框 IoU≥0.3 | IoU≥0.5 | 平均 IoU | 中位 IoU | 正图 top-1 分数 | 负图 top-1 分数 |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        md.append(f"| {r.scheme} | {r['R@1@0.3']:.4f} | {r['R@1@0.5']:.4f} | "
                  f"{r.top1_meanIoU:.4f} | {r.top1_medianIoU:.4f} | "
                  f"{r.top1_score_pos:.2f} | {r.top1_score_neg:.2f} |")
    (out / "top1_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
