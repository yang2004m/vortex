"""Build the two image lists used by every scheme.

Set A : the 354 audited images (150 human boxes + 204 non-vortex) -> out-of-fold.
Set B : 8 images drawn from elsewhere in /root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/data (never encoded before).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common_io as C  # noqa: E402


def build_set_a() -> pd.DataFrame:
    ann = pd.read_csv(C.ANN_CSV)
    neg = pd.read_csv(C.ROOT / "aurora_qwen_embedding_study" / "data" / "annotations" / "negative_images.csv")
    fold = C.folds()

    rows = []
    for _, r in ann.iterrows():
        iid = str(r["image_id"])
        box = r.get("box_xyxy")
        b = json.loads(box) if isinstance(box, str) and box.strip().startswith("[") else None
        rows.append({"image_id": iid, "path": str(r["path"]), "label": 1,
                     "batch": str(r.get("batch", "")), "outer_fold": fold.get(iid, -1),
                     "has_gt": int(b is not None and len(b) == 4),
                     "gt_x0": b[0] if b else float("nan"), "gt_y0": b[1] if b else float("nan"),
                     "gt_x1": b[2] if b else float("nan"), "gt_y1": b[3] if b else float("nan")})
    for _, r in neg.iterrows():
        iid = str(r["image_id"])
        rows.append({"image_id": iid, "path": str(r["path"]), "label": 0,
                     "batch": str(r.get("batch", "")), "outer_fold": fold.get(iid, -1),
                     "has_gt": 0, "gt_x0": float("nan"), "gt_y0": float("nan"),
                     "gt_x1": float("nan"), "gt_y1": float("nan")})
    df = pd.DataFrame(rows)
    df = df[df["outer_fold"] >= 0].reset_index(drop=True)
    df["path_exists"] = [Path(p).exists() for p in df["path"]]
    return df


def build_set_b() -> pd.DataFrame:
    picks = [
        ("B01_data1_001", C.DATA / "1" / "001.jpg", "data/1 (label 1 folder)"),
        ("B02_data11_20031222", C.DATA / "11" / "c_N20031222G141131.jpg", "data/11"),
        ("B03_tscam_train1", C.DATA / "Aurora-tscam调整后" / "train" / "1" / "c_N20031219G033143.jpg",
         "Aurora-tscam train/1"),
        ("B04_tscam_val0", C.DATA / "Aurora-tscam调整后" / "val" / "0" / "h_N20080201G050310.jpg",
         "Aurora-tscam val/0"),
        ("B05_yrs_radial", C.DATA / "Yellow River Station All-sky imager aurora dataset" / "Yellow River Station All-sky imager aurora dataset" / "Dataset1" / "Dataset1" / "radial" / "辐射冕状001.jpg",
         "YRS Dataset1/radial (vortex-like)"),
        ("B06_yrs_arc", C.DATA / "Yellow River Station All-sky imager aurora dataset" / "Yellow River Station All-sky imager aurora dataset" / "Dataset1" / "Dataset1" / "arc" / "弧状001.jpg",
         "YRS Dataset1/arc (non-vortex)"),
        ("B07_event_20180324", C.DATA / "Event" / "ZFWI15180_20180324_215610_5577_04S.png", "Event/20180324"),
        ("B08_event_20180324b", C.DATA / "Event" / "ZFWI15180_20180324_215620_5577_04S.png", "Event/20180324"),
    ]
    rows = []
    for iid, p, note in picks:
        rows.append({"image_id": iid, "path": str(p), "label": -1, "batch": "new_data",
                     "outer_fold": -1, "has_gt": 0, "gt_x0": float("nan"),
                     "gt_y0": float("nan"), "gt_x1": float("nan"), "gt_y1": float("nan"),
                     "note": note, "path_exists": Path(p).exists()})
    return pd.DataFrame(rows)


def main() -> None:
    out = C.WORK / "data"
    out.mkdir(parents=True, exist_ok=True)
    a = build_set_a()
    b = build_set_b()
    a.to_csv(out / "images_A.csv", index=False, encoding="utf-8-sig")
    b.to_csv(out / "images_B.csv", index=False, encoding="utf-8-sig")
    print("SET_A", len(a), "pos", int((a.label == 1).sum()), "gt", int(a.has_gt.sum()),
          "missing_files", int((~a.path_exists).sum()))
    print("SET_A folds", a.outer_fold.value_counts().sort_index().to_dict())
    print("SET_B", len(b), "missing_files", int((~b.path_exists).sum()))
    print(b[["image_id", "path_exists"]].to_string())


if __name__ == "__main__":
    main()
