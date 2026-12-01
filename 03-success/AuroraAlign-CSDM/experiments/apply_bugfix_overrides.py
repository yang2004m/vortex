"""Apply the two post-hoc bug-fix overrides (documented, reproducible).

Bug 1 — prototype learning-rate grid
    ``cv._grid`` returned ``lr=0`` for the class-prototype baseline, so D8 was
    trained with a zero learning rate.  Fixed: the lr grid is searched.
    The affected rows are removed from ``runs_baseline.csv`` / ``runs_g3.csv``
    and replaced by ``runs_d8fix.csv``.

Bug 2 — bilinear low-rank perturbation in D3
    ``U = QR(U0 + B C^T)`` has **exactly zero** gradient w.r.t. both B and C at
    B = C = 0 (the perturbation is bilinear), so the common subspace never
    moved and D3 was numerically identical to D2.  Fixed by training a single
    factor against a fixed random basis: ``U = QR(U0 + B A^T)``.
    The affected rows are removed from ``runs_g1.csv`` and replaced by
    ``runs_d3fix.csv``.

Run this once after the fixed reruns finish, then re-run phase0b (report-only),
phase7, figures and reports.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from csdm_utils.common import P, save_csv  # noqa: E402

P4 = ROOT / "results" / "phase4"
P0B = ROOT / "results" / "phase0b"


def drop_rows(path: Path, methods) -> None:
    if not path.exists():
        return
    d = pd.read_csv(path)
    before = len(d)
    d = d[~d["method"].isin(methods)]
    save_csv(path, d)
    print(f"{path.name}: {before} -> {len(d)} rows (dropped {sorted(methods)})")


def main() -> None:
    p = P()
    for f in ("runs_d8fix.csv", "runs_d3fix.csv"):
        if not (P4 / f).exists():
            raise SystemExit(f"missing {f}; run the fixed jobs first")
    drop_rows(P4 / "runs_baseline.csv", {"D8"})
    drop_rows(P4 / "runs_g3.csv", {"D8"})
    drop_rows(P4 / "runs_g1.csv", {"D3"})
    # keep the baseline report consistent with the fixed D8 rerun
    if (P0B / "runs_baseline.csv").exists():
        drop_rows(P0B / "runs_baseline.csv", {"D8"})
    print("OVERRIDES_OK")


if __name__ == "__main__":
    main()
