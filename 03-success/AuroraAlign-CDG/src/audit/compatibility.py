"""Standardised compatibility encoding  C_ij in {M, P, X, U}.

The original Codex strings are retained verbatim in ``status_raw``; the
standardised single-letter code is added next to them.  Partial / Mismatch /
Unknown are never collapsed into a negative class.
"""
from __future__ import annotations

import pandas as pd

STATUS_MAP = {"match": "M", "partial": "P", "mismatch": "X", "unknown": "U"}
VALID = set(STATUS_MAP)

COLUMNS = ["region_id", "text_id", "text_bank", "status_raw", "status",
           "review_status", "expert_verified", "eligible_for_training"]


def standardize(comp: pd.DataFrame) -> pd.DataFrame:
    """Return the compatibility table with a standardised ``status`` column."""
    d = comp.copy()
    d["status_raw"] = d["compatibility"].astype(str).str.strip().str.lower()
    bad = sorted(set(d["status_raw"]) - VALID)
    if bad:
        raise ValueError(f"unknown compatibility values: {bad}")
    d["status"] = d["status_raw"].map(STATUS_MAP)
    return d


def status_counts(d: pd.DataFrame) -> dict:
    return d["status"].value_counts().reindex(["M", "P", "X", "U"]).fillna(0).astype(int).to_dict()


def build_long_table(comp: pd.DataFrame) -> pd.DataFrame:
    """Canonical long table (39648 rows) with the standardised code."""
    d = standardize(comp)
    keep = [c for c in COLUMNS if c in d.columns]
    return d[keep].copy()


