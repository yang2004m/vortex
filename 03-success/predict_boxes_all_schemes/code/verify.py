"""Structural audit of every scheme's prediction file.

Checks per scheme
  * files present for Set A / Set B
  * every image of the split is covered
  * exactly 5 rows per image, ranks 1..5, scores non-increasing
  * boxes inside the image, finite scores
  * Set A fold column equals the manifest fold (out-of-fold discipline)
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_io as C  # noqa: E402

SCHEMES = ["AuroraAlign", "AuroraAlign-CDG", "AuroraAlign-CSDM", "AuroraAlign-MSP",
           "AuroraAlign-ECPR", "AuroraAlign-HVRG", "AuroraAlign-SP",
           "GeoAurora-VL", "GeoAurora-VL-v2"]


def audit(scheme: str, split: str, dims: Dict[str, tuple]) -> List[str]:
    problems: List[str] = []
    p = C.WORK / "preds" / f"{scheme}_{split}.csv"
    if not p.exists():
        return [f"{split}: FILE MISSING ({p.name})"]
    df = pd.read_csv(p)
    imgs = C.load_images(split)
    want = set(imgs.image_id.astype(str))
    got = set(df.image_id.astype(str))
    missing = want - got
    if missing:
        problems.append(f"{split}: {len(missing)} images missing (e.g. {sorted(missing)[:3]})")
    if len(got - want):
        problems.append(f"{split}: {len(got - want)} unexpected image ids")
    bad_rows = []
    for iid, g in df.sort_values("rank").groupby("image_id"):
        if len(g) != 5:
            bad_rows.append(f"{iid}:{len(g)}rows")
            continue
        if list(g["rank"]) != [1, 2, 3, 4, 5]:
            bad_rows.append(f"{iid}:rank")
        s = g["score"].to_numpy(float)
        if not np.all(np.isfinite(s)):
            bad_rows.append(f"{iid}:nonfinite")
        elif np.any(np.diff(s) > 1e-6):
            bad_rows.append(f"{iid}:unsorted")
        b = g[["x0", "y0", "x1", "y1"]].to_numpy(float)
        if np.any(b[:, 2] <= b[:, 0]) or np.any(b[:, 3] <= b[:, 1]):
            bad_rows.append(f"{iid}:degenerate")
        W, H = dims.get(iid, (1e9, 1e9))
        if b[:, 0].min() < -1 or b[:, 1].min() < -1 or b[:, 2].max() > W + 1 or b[:, 3].max() > H + 1:
            bad_rows.append(f"{iid}:outofbounds({W}x{H})")
    if bad_rows:
        problems.append(f"{split}: {len(bad_rows)} malformed images (e.g. {bad_rows[:3]})")
    if split == "A":
        fold = C.folds()
        bad_fold = [i for i, f in zip(df.image_id, df.fold)
                    if i in fold and f >= 0 and int(f) != fold[i]]
        if bad_fold:
            problems.append(f"A: {len(bad_fold)} images scored by the wrong fold "
                            f"(leakage; e.g. {bad_fold[:3]})")
        n_fold = df[["image_id", "fold"]].drop_duplicates()
        n_fold["fold"] = n_fold["fold"].astype(int)
        if (n_fold["fold"] >= 0).sum():
            problems.append("A: folds used = " + str(sorted(n_fold[n_fold.fold >= 0].fold.unique())))
    return problems


def main() -> None:
    dims: Dict[str, tuple] = {}
    for split in ("A", "B"):
        for _, r in C.load_images(split).iterrows():
            try:
                with Image.open(r["path"]) as im:
                    dims[str(r["image_id"])] = im.size
            except Exception:
                pass
    report = {}
    for s in SCHEMES:
        probs = audit(s, "A", dims) + audit(s, "B", dims)
        report[s] = probs
        print(f"=== {s} ===")
        print("\n".join("   " + x for x in probs) if probs else "   OK")
    out = C.WORK / "results"
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit.txt").write_text(
        "\n\n".join(f"=== {s} ===\n" + ("\n".join(p) if p else "OK")
                    for s, p in report.items()), encoding="utf-8")
    print("AUDIT_DONE")


if __name__ == "__main__":
    main()
