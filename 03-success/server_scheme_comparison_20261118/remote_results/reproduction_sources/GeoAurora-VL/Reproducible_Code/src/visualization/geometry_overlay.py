"""Geometry visualisation: original crop, structure mask, skeleton, curvature, winding."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402


def save_geometry_panel(debug: Dict, out_path: Path, title: str = "") -> None:
    img = debug["image"]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.2))
    axes[0].imshow(img, cmap="gray"); axes[0].set_title("preprocessed", fontsize=8)
    axes[1].imshow(img, cmap="gray"); axes[1].imshow(debug["structure"], alpha=0.35, cmap="autumn")
    axes[1].set_title("arc mask", fontsize=8)
    axes[2].imshow(debug["response"], cmap="viridis"); axes[2].set_title("line response", fontsize=8)
    axes[3].imshow(img, cmap="gray")
    skel = debug["skeleton"]
    ys, xs = np.nonzero(skel)
    axes[3].plot(xs, ys, ".", ms=0.8, color="cyan")
    ys2, xs2 = np.nonzero(debug["routeB_skeleton"])
    axes[3].plot(xs2, ys2, ".", ms=0.5, color="orange", alpha=0.5)
    axes[3].set_title(f"skeleton (frangi=cyan, tophat=orange)\nagree={debug['agreement']:.2f}", fontsize=7)
    axes[4].imshow(img, cmap="gray")
    for p in debug["paths"]:
        axes[4].plot(p[:, 1], p[:, 0], "-", lw=0.8, alpha=0.8)
    cy, cx = debug["winding_center"]
    if np.isfinite(cy) and np.isfinite(cx):
        axes[4].add_patch(Circle((cx, cy), 3, fill=False, ec="red", lw=1.2))
    axes[4].set_title("paths + winding centre", fontsize=8)
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=9)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def overlay_winding(ax, img, winding_map, alpha=0.5):
    im = ax.imshow(img, cmap="gray")
    ax.imshow(winding_map, cmap="inferno", alpha=alpha, vmin=0, vmax=max(0.5, float(np.nanmax(winding_map))))
    return im
