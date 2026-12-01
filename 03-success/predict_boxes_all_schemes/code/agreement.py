"""Pairwise agreement of the nine schemes' top-1 boxes on Set A.

Two numbers per pair
  same   : fraction of images whose top-1 box is (numerically) identical
  meanIoU: mean IoU of the top-1 boxes
This exposes which "different" schemes are effectively the same box regressor.
"""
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


def top1(scheme: str):
    p = C.WORK / "preds" / f"{scheme}_A.csv"
    df = pd.read_csv(p)
    df = df[df["rank"] == 1]
    return {str(i): b for i, b in zip(df.image_id, df[["x0", "y0", "x1", "y1"]].to_numpy(float))}


def main() -> None:
    t = {s: top1(s) for s in SCHEMES}
    same = pd.DataFrame(index=SCHEMES, columns=SCHEMES, dtype=float)
    miou = pd.DataFrame(index=SCHEMES, columns=SCHEMES, dtype=float)
    for a in SCHEMES:
        for b in SCHEMES:
            ids = sorted(set(t[a]) & set(t[b]))
            if not ids:
                continue
            eq, ious = [], []
            for i in ids:
                x, y = t[a][i], t[b][i]
                eq.append(float(np.allclose(x, y, atol=1e-3)))
                ious.append(C.iou(x, y))
            same.loc[a, b] = round(float(np.mean(eq)), 3)
            miou.loc[a, b] = round(float(np.mean(ious)), 3)
    out = C.WORK / "results"
    out.mkdir(parents=True, exist_ok=True)
    same.to_csv(out / "top1_identical_fraction.csv", encoding="utf-8-sig")
    miou.to_csv(out / "top1_mean_iou.csv", encoding="utf-8-sig")
    print("=== top-1 完全相同比例 ===")
    print(same.to_string())
    print("\n=== top-1 平均 IoU ===")
    print(miou.to_string())

    lines = ["| 方案对 | 同一 top-1 框比例 | top-1 平均 IoU |", "|---|---:|---:|"]
    pairs = []
    for i, a in enumerate(SCHEMES):
        for b in SCHEMES[i + 1:]:
            pairs.append((a, b, float(same.loc[a, b]), float(miou.loc[a, b])))
    for a, b, s, m in sorted(pairs, key=lambda r: -r[2])[:14]:
        lines.append(f"| {a} ↔ {b} | {s:.3f} | {m:.3f} |")
    (out / "agreement.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
