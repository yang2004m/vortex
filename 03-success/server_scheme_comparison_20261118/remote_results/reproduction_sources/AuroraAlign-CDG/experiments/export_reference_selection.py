"""Export the selected local references (IDs + coordinates) for inspection."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cdg_utils.common import P, ensure_dirs, load_config, logger, save_csv  # noqa: E402
from data.bundle import load_bundle  # noqa: E402
from evaluation.localize import EvalCache  # noqa: E402
from reference.local_reference import local_reference  # noqa: E402


def main() -> None:
    p = ensure_dirs()
    log = logger("export_reference_selection", p["out_reports"])
    cfg = load_config("differential")
    data = load_bundle(with_candidates=True)
    cache = EvalCache(data, load_config("evaluation"))
    rows = []
    for fold in (0, 1):
        c = cache.get(fold, "test")
        out = local_reference(c["emb"], c["boxes"], cfg)
        for iid, rr in c["rows"].items():
            for j in rr:
                b = c["boxes"][j]
                rows.append({"fold": fold, "image_id": iid,
                             "candidate_patch_id": c["idx"].iloc[j]["patch_id"],
                             "candidate_xmin": b[0], "candidate_ymin": b[1],
                             "candidate_xmax": b[2], "candidate_ymax": b[3],
                             "n_refs": int(out["counts"][j]),
                             "dispersion": round(float(out["dispersion"][j]), 4)})
                for rank, k in enumerate(out["idxs"][j]):
                    rb = c["boxes"][k]
                    rows.append({"fold": fold, "image_id": iid,
                                 "candidate_patch_id": c["idx"].iloc[j]["patch_id"],
                                 "candidate_xmin": b[0], "candidate_ymin": b[1],
                                 "candidate_xmax": b[2], "candidate_ymax": b[3],
                                 "n_refs": int(out["counts"][j]),
                                 "dispersion": round(float(out["dispersion"][j]), 4),
                                 "ref_rank": rank + 1,
                                 "ref_patch_id": c["idx"].iloc[k]["patch_id"],
                                 "ref_xmin": rb[0], "ref_ymin": rb[1],
                                 "ref_xmax": rb[2], "ref_ymax": rb[3]})
    df = pd.DataFrame(rows)
    save_csv(ROOT / "results/phase3/reference_selection.csv", df)
    log.info("reference selection rows: %d", len(df))
    print("REF_EXPORT_OK")


if __name__ == "__main__":
    main()
