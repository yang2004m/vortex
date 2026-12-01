"""Reliability gate features and fitting helpers."""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def build_features(df: pd.DataFrame, features: List[str]) -> np.ndarray:
    X = df[list(features)].astype(float)
    X = X.fillna(X.median()).fillna(0.0)
    return X.replace([np.inf, -np.inf], 0.0).to_numpy()


def fit_gate(df: pd.DataFrame, labels: np.ndarray, features: List[str], C: float = 0.1
             ) -> Tuple[StandardScaler, LogisticRegression]:
    X = build_features(df, features)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=500, C=C, class_weight="balanced").fit(sc.transform(X), labels)
    return sc, clf


def apply_gate(df: pd.DataFrame, sc: StandardScaler, clf: LogisticRegression,
               features: List[str]) -> np.ndarray:
    return clf.predict_proba(sc.transform(build_features(df, features)))[:, 1]


def gate_summary(q: np.ndarray) -> Dict:
    return {"mean": float(np.mean(q)), "std": float(np.std(q)),
            "frac_open": float((q > 0.5).mean())}
