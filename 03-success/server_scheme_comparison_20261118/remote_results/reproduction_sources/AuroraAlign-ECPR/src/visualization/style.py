"""Visual style for all AuroraAlign-ECPR figures (matplotlib only, no CJK fonts)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLORS = {
    "match": "#1f77b4",
    "partial": "#ff7f0e",
    "mismatch": "#d62728",
    "unknown": "#7f7f7f",
    "A0": "#7f7f7f", "A1": "#9467bd", "A2": "#8c564b", "A3": "#1f77b4",
    "A4": "#d62728", "A4u": "#e377c2", "A5": "#ff7f0e", "A6": "#2ca02c",
    "A7": "#17becf", "A8": "#bcbd22",
}

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": 300,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.autolayout": False,
})


def save(fig, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
    return out


