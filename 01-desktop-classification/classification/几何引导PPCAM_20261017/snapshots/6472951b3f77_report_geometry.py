"""Reproducible, CPU-only figures/report for the isolated geometry PPCAM pilot.

Reads original images and signed experiment outputs; never loads a model or runs
inference.  --raw-only can be used before training.  The default refuses partial
training/evaluation rather than inventing a completed result.  Actual visual QA
is a separate, hash-bound review; programmatic export is never called visual QA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "reports" / "matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PRIMARY = ("source", "baseline_final", "geometry_final")
MAPS = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
MAP_LABELS = ("SAF", "SA x SAF", "PSA", "PSA x SAF")
LABELS = {"source": "Source", "baseline_final": "Baseline final",
          "geometry_final": "Geometry final", "geometry_prior_off": "Geometry prior off"}
COLORS = {"source": "#777777", "baseline_final": "#0072B2", "geometry_final": "#D55E00",
          "baseline": "#0072B2", "geometry": "#D55E00"}
STYLE = {"source": ("s", ":"), "baseline": ("o", "--"), "geometry": ("^", "-")}
QA_ITEMS = ["glyphs", "cropping", "text overlap", "panel alignment", "panel spacing",
            "color and grayscale separation", "data coverage", "cross-panel scales"]
SKILL_SCRIPTS = Path(r"C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts")


def sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, records):
    records = list(records)
    if not records:
        raise ValueError("Empty figure source table: " + str(path))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(dict.fromkeys(name for row in records for name in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        for row in records:
            writer.writerow({name: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict, tuple)) else value
                             for name, value in row.items()})


def profile(records):
    """Minimal transparent EDA: type, n, missingness, ranges, group sizes."""
    result = {"rows": len(records), "columns": {}}
    names = list(dict.fromkeys(name for row in records for name in row))
    for name in names:
        present = [row.get(name) for row in records if row.get(name) not in (None, "")]
        column = {"n_present": len(present), "n_missing": len(records) - len(present)}
        if not present:
            column.update(type="empty", unique=0)
            result["columns"][name] = column
            continue
        try:
            values = np.asarray([float(value) for value in present], dtype=float)
        except (TypeError, ValueError):
            column.update(type="categorical_or_structured", unique=len({str(value) for value in present}))
        else:
            if not np.isfinite(values).all():
                raise ValueError("Non-finite numeric source column: " + name)
            q1, q3 = np.quantile(values, [.25, .75])
            iqr = q3 - q1
            stdev = float(values.std())
            column.update(type="numeric", min=float(values.min()), max=float(values.max()),
                          median=float(np.median(values)), mean=float(values.mean()),
                          std_population=stdev, unique=len(np.unique(values)),
                          quartile_25=float(q1), quartile_75=float(q3),
                          tukey_outlier_count=int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()),
                          population_skew=float(np.mean(((values - values.mean()) / stdev) ** 3)) if stdev else None)
        result["columns"][name] = column
    for key in ("split", "class_id", "name", "map", "gate", "arm"):
        if key in names:
            result[key + "_counts"] = dict(Counter(str(row.get(key)) for row in records))
    numeric = [name for name, column in result["columns"].items()
               if column["type"] == "numeric" and column["n_missing"] == 0 and column["std_population"] > 0]
    if 2 <= len(numeric) <= 20:
        result["pearson_correlation"] = {"columns": numeric,
             "matrix": np.corrcoef(np.asarray([[float(row[name]) for name in numeric] for row in records]).T).tolist(),
             "interpretation": "Descriptive only; dependence/shared-source structure is not corrected and correlation is not causation"}
    return result


def uniform_select(records, count):
    records = sorted(records, key=lambda row: row["relative_path"].casefold())
    if len(records) < count:
        raise RuntimeError("Insufficient source images for fixed EDA selection")
    return [records[round(index * (len(records) - 1) / (count - 1))] for index in range(count)]


def setup_style():
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8,
                         "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.unicode_minus": True,
                         "figure.constrained_layout.use": True, "savefig.facecolor": "white"})


def label_panels(axes):
    for index, ax in enumerate(np.asarray(axes).ravel()):
        ax.set_title(chr(97 + index), loc="left", fontweight="bold", pad=7)


class FigureWriter:
    def __init__(self, root):
        self.root = root
        self.directory = root / "figures"
        self.preview = root / "reports" / "visual_review"
        self.sources = root / "reports" / "source_data"
        for directory in (self.directory, self.preview, self.sources):
            directory.mkdir(parents=True, exist_ok=True)
        self.entries, self.contracts, self.eda = [], [], {}
        self.audit_layout = None
        module_file = SKILL_SCRIPTS / "visual_qa.py"
        if module_file.exists():
            spec = importlib.util.spec_from_file_location("geometry_figure_visual_qa", module_file)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.audit_layout = module.audit_layout
        exporter_file = SKILL_SCRIPTS / "export_figure.py"
        if not exporter_file.exists():
            raise FileNotFoundError("Required scientific figure export gate is unavailable: " + str(exporter_file))
        spec = importlib.util.spec_from_file_location("geometry_controlled_figure_export", exporter_file)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.export_figure = module.export_figure
        self.exporter_source = dict(path=str(exporter_file), sha256=sha(exporter_file))

    def save(self, fig, stem, category, claim, source_records, sources=None, chart="", caveat=""):
        table = self.sources / (stem + ".csv")
        write_csv(table, source_records)
        self.eda[stem] = profile(source_records)
        issues = self.audit_layout(fig) if self.audit_layout else [("WARN", "Skill layout helper unavailable; no fallback visual pass assumed")]
        if any(severity == "FAIL" for severity, _ in issues):
            plt.close(fig)
            raise RuntimeError("Figure layout/glyph failure: " + stem + " " + str(issues))
        # The skill exporter enforces supported formats and vector font types.
        # tight=False preserves the explicitly designed 7.2-inch final width;
        # constrained_layout and the preceding audit handle clipping. Set figure
        # DPI as well, because the helper only passes dpi for raster formats and
        # embedded scientific image layers in PDF/SVG must retain full detail.
        final_size = tuple(fig.get_size_inches())
        fig.set_dpi(600)
        paths = [Path(path) for path in self.export_figure(
            fig, basename=str(self.directory / stem), formats=["png", "pdf", "svg"],
            dpi=600, size_inches=final_size, grayscale_preview=False,
            tight=False, pad_inches=0, transparent=False)]
        preview = self.preview / (stem + ".png")
        fig.savefig(preview, dpi=150, facecolor="white")
        gray = self.preview / (stem + "_grayscale.png")
        with Image.open(preview) as image:
            image.convert("L").save(gray, dpi=(150, 150))
        plt.close(fig)
        png = self.directory / (stem + ".png")
        with Image.open(png) as image:
            dpi = image.info.get("dpi", (0, 0))
            if min(dpi) < 599:
                raise RuntimeError("PNG missing 600 dpi metadata")
            dimensions = list(image.size)
        svg = self.directory / (stem + ".svg")
        if "<text" not in svg.read_text(encoding="utf-8"):
            raise RuntimeError("SVG has no editable text")
        entry = dict(stem=stem, category=category, question="q1", chart=chart,
                     source_csv=str(table), source_csv_sha256=sha(table),
                     source_files=[dict(path=str(path), sha256=sha(path)) for path in (sources or [])],
                     controlled_exporter=self.exporter_source,
                     files=[dict(path=str(path), sha256=sha(path)) for path in paths],
                     color_preview=str(preview), color_preview_sha256=sha(preview),
                     grayscale_preview=str(gray), grayscale_preview_sha256=sha(gray),
                     png_dimensions=dimensions, dpi=list(dpi), layout_issues=issues,
                     actual_visual_review="pending")
        self.entries.append(entry)
        self.contracts.append(dict(stem=stem, question="q1", category=category,
             core_claim=claim, evidence_chain=chart, layout="quantitative grid" if category != "flow" else "code-derived schematic",
             backend="Matplotlib", publication="7.2in double-column, Arial 7-9pt, 600dpi PNG + TrueType PDF + editable SVG",
             uncertainty="Single seed: no confidence intervals or significance claim; all underlying cases remain visible where applicable",
             source_csv=str(table), source_paths=[str(path) for path in (sources or [])],
             caveat=caveat, vector_raster_exception="Embedded original image/feature raster is necessary for image plates and heatmaps only"))
        print("Rendered " + stem, flush=True)


def prepare_raw(root, writer):
    import torch
    from geometry_features import compute_geometry
    config = read_json(root / "config.json")
    torch.set_num_threads(int(config.get("torch_threads", 4)))
    manifest_path = root / "results" / "input_manifest.csv"
    manifest = rows(manifest_path)
    if len(manifest) != 5475 or sum(row["split"] == "train" for row in manifest) != 4380:
        raise RuntimeError("Original split manifest counts changed")
    counts = [dict(split=split, class_id=label, image_count=sum(row["split"] == split and int(row["class_id"]) == label for row in manifest))
              for split in ("train", "val") for label in (0, 1)]
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    positions = np.arange(4)
    bars = ax.barh(positions, [row["image_count"] for row in counts], color=["#999999", "#0072B2"] * 2,
                   hatch=["//", "", "//", ""], edgecolor="white", height=.65)
    ax.set_yticks(positions, [row["split"].title() + " / class " + str(row["class_id"]) for row in counts])
    ax.invert_yaxis(); ax.set_xlabel("Image count (unchanged split)")
    ax.set_xlim(0, max(row["image_count"] for row in counts) * 1.14)
    for bar, row in zip(bars, counts):
        ax.text(bar.get_width() + 20, bar.get_y() + bar.get_height() / 2, str(row["image_count"]), va="center")
    writer.save(fig, "raw_q1_split_counts", "raw", "The pilot preserves the original train/validation class counts.", counts,
                [manifest_path], "Horizontal count bars (counts, not replicated means)", "Known same-source overlap risk is retained; this is not an independent generalization set.")

    selection = []
    for split in ("train", "val"):
        for label in (0, 1):
            selection += uniform_select([row for row in manifest if row["split"] == split and int(row["class_id"]) == label], 16)
    selected_path = root / "reports" / "raw_preregistered_selection.json"
    selected_spec = dict(selection="16 uniformly spaced filename-order records in each split/class stratum, chosen without model outputs", records=selection)
    if selected_path.exists() and read_json(selected_path) != selected_spec:
        raise RuntimeError("Raw EDA selection changed")
    write_json(selected_path, selected_spec)
    pixel_rows, features = [], {}
    # Four illustration records are fixed by filename order, one in each stratum.
    plate_rows = [selection[index] for index in (7, 23, 39, 55)]
    plate_paths = {row["absolute_path"] for row in plate_rows}
    for index, record in enumerate(selection):
        path = Path(record["absolute_path"])
        if sha(path) != record["sha256"]:
            raise RuntimeError("Original input hash changed: " + str(path))
        with Image.open(path) as source:
            pixels = np.asarray(source.convert("L").resize((440, 440), Image.Resampling.BILINEAR), dtype=np.float32) / 255.
        tensor = torch.from_numpy(pixels.copy())[None, None] * 2 - 1
        with torch.inference_mode():
            full = compute_geometry(tensor)["full"][0].numpy()
        item = dict(split=record["split"], class_id=int(record["class_id"]), relative_path=record["relative_path"],
                    input_sha256=record["sha256"], mean_intensity=float(pixels.mean()), intensity_std=float(pixels.std()),
                    intensity_p95=float(np.quantile(pixels, .95)), ridge_mean=float(full[0].mean()),
                    coherence_weighted_mean=float(full[3].mean()), bend_weighted_mean=float(full[4].mean()))
        pixel_rows.append(item)
        if str(path) in plate_paths:
            features[str(path)] = (pixels, full)
        if (index + 1) % 16 == 0:
            print("CPU raw geometry EDA " + str(index + 1) + "/64", flush=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for label, color, marker in ((0, "#777777", "o"), (1, "#0072B2", "^")):
        group = [row for row in pixel_rows if row["class_id"] == label]
        axes[0].hist([row["mean_intensity"] for row in group], bins=np.linspace(0, 1, 17),
                     histtype="step", lw=1.5, color=color, linestyle="--" if label == 0 else "-", label=f"Class {label} (n=32)")
        axes[1].scatter([row["mean_intensity"] for row in group], [row["ridge_mean"] for row in group],
                        marker=marker, color=color, s=22, alpha=.75, label=f"Class {label}")
    axes[0].set(xlabel="Mean intensity [0, 1]", ylabel="Image count", xlim=(0, 1))
    axes[1].set(xlabel="Mean intensity [0, 1]", ylabel="Mean automatic ridge response",
                ylim=(0, max(.01, max(row["ridge_mean"] for row in pixel_rows) * 1.15)), xlim=(0, 1))
    for ax in axes:
        ax.legend(loc="upper right", frameon=False)
    label_panels(axes)
    writer.save(fig, "raw_q1_intensity_geometry", "raw", "Inspect intensity distribution and its relation to the automatic ridge prior before interpreting that prior as geometry.", pixel_rows,
                [manifest_path, selected_path], "Histogram + individual-image scatter", "n=64 fixed EDA images; automatic ridge response is not vortex ground truth; no inferential test.")

    fig, axes = plt.subplots(4, 4, figsize=(7.2, 7.4))
    arrays, source_records = {}, []
    for row_index, record in enumerate(plate_rows):
        pixels, full = features[record["absolute_path"]]
        theta = .5 * np.arctan2(full[2], full[1])
        # Axial direction encoded as line segments over a grayscale ridge image.
        axes[row_index, 0].imshow(pixels, cmap="gray", vmin=0, vmax=1)
        axes[row_index, 1].imshow(full[0], cmap="cividis", vmin=0, vmax=1)
        axes[row_index, 2].imshow(pixels, cmap="gray", vmin=0, vmax=1)
        yy, xx = np.mgrid[11:440:22, 11:440:22]
        angles = theta[yy, xx]; mass = full[0, yy, xx]
        valid = mass > .15
        axes[row_index, 2].quiver(xx[valid], yy[valid], np.cos(angles[valid]), np.sin(angles[valid]),
                                  color="#E69F00", angles="xy", scale_units="xy", scale=.09,
                                  headwidth=0, headlength=0, headaxislength=0, pivot="mid", width=.007,
                                  edgecolors="black", linewidths=.35)
        axes[row_index, 3].imshow(full[4], cmap="cividis", vmin=0, vmax=1)
        for col in range(4):
            axes[row_index, col].set(xticks=[], yticks=[])
            if row_index == 0:
                axes[row_index, col].set_title(("Original", "Ridge [0,1]", "Axial direction", "Weighted bend [0,1]")[col])
        axes[row_index, 0].set_ylabel(record["split"] + " / class " + record["class_id"], fontsize=8)
        arrays[f"case{row_index}_intensity"] = pixels
        arrays[f"case{row_index}_geometry"] = full
        source_records.append(dict(case=row_index, relative_path=record["relative_path"], path=record["absolute_path"],
                                   input_sha256=record["sha256"], array_keys=[f"case{row_index}_intensity", f"case{row_index}_geometry"]))
    array_path = writer.sources / "raw_q1_geometry_examples_arrays.npz"
    np.savez_compressed(array_path, **arrays)
    scalar = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap="cividis")
    fig.colorbar(scalar, ax=axes[:, [1, 3]].ravel().tolist(), fraction=.025, pad=.015,
                 label="Automatic response (not probability)")
    writer.save(fig, "raw_q1_geometry_examples", "raw", "Make automatic ridge, axial direction and bend hints inspectable on fixed examples from both labels and splits.", source_records,
                [selected_path, array_path], "Original image + feature image plate, common [0,1] scales", "Four path-selected examples, not selected for model effect. Direction segments are axial; bend is not physical vorticity. Raster embedding is required for original images.")
    return pixel_rows


def training_figures(root, writer, config):
    histories = {arm: rows(root / "results" / "training" / arm / "epoch_metrics.csv") for arm in ("baseline", "geometry")}
    for arm, history in histories.items():
        if [int(row["epoch"]) for row in history] != list(range(1, int(config["epochs"]) + 1)):
            raise RuntimeError("Complete training history required: " + arm)
    all_rows = [row for history in histories.values() for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for arm, history in histories.items():
        x = [int(row["epoch"]) for row in history]
        marker, style = STYLE[arm]
        for ax, key in zip(axes, ("val_accuracy", "val_loss")):
            ax.plot(x, [float(row[key]) * (100 if key.endswith("accuracy") else 1) for row in history],
                    color=COLORS[arm], linestyle=style, marker=marker, ms=3, lw=1.3, label=arm.title())
    axes[0].set(ylabel="Validation accuracy (%)", ylim=(0, 100))
    axes[1].set(ylabel="Validation classification loss")
    for ax in axes:
        ax.set(xlabel="Fine-tuning epoch", xticks=[1, 3, 6, 9, 12]); ax.legend(frameon=False)
    label_panels(axes)
    writer.save(fig, "process_q1_classification_curves", "process", "Show paired validation trajectories without selecting by localization performance.", all_rows,
                [root / "results" / "training" / arm / "epoch_metrics.csv" for arm in histories], "Epoch curves, two paired single-seed arms", "Primary endpoint is epoch12, best validation classification including epoch0 is secondary; no error bars from a single seed.")

    geometry = histories["geometry"]
    keys = [key for key in geometry[0] if key.startswith("aux_") and key != "aux_total"]
    if not keys:
        raise RuntimeError("Geometry component losses are missing")
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.9))
    for index, (ax, key) in enumerate(zip(axes.ravel(), keys)):
        ax.plot([int(row["epoch"]) for row in geometry], [float(row[key]) for row in geometry],
                color="#0072B2", marker="o", ms=2.5, lw=1.2)
        ax.set(xlabel="Epoch", ylabel="Auxiliary loss (raw)", xticks=[1, 6, 12])
        ax.set_title(key.removeprefix("aux_").replace("_", " "))
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
        ax.text(.03, .85, "Image-derived hints\nNo vortex spatial labels\nNo temporal supervision\nExternal loss weight = " + str(config["auxiliary_loss_weight"]), transform=ax.transAxes, va="top", linespacing=1.6)
    writer.save(fig, "process_q1_geometry_losses", "process", "Check whether each auxiliary geometry component is optimized; a low loss does not prove vortex localization.", geometry,
                [root / "results" / "training" / "geometry" / "epoch_metrics.csv"], "Small-multiple component loss curves", "Raw unweighted components are shown separately; automatic hints are noisy and also describe non-vortex arcs.")

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9))
    for arm, history in histories.items():
        marker, style = STYLE[arm]
        for ax, key, multiplier in zip(axes, ("used_lr", "geometry_strength", "mean_gradient_norm"), (1e6, 1, 1)):
            ax.plot([int(row["epoch"]) for row in history], [float(row[key]) * multiplier for row in history],
                    color=COLORS[arm], linestyle=style, marker=marker, ms=3, lw=1.2, label=arm.title())
            ax.set(xlabel="Epoch", xticks=[1, 6, 12])
    axes[0].set_ylabel("Learning rate (x 1e-6)")
    axes[1].set_ylabel("Geometry logit strength")
    axes[1].set_ylim(-.02, float(config["maximum_geometry_strength"]) * 1.12)
    axes[2].set_ylabel("Mean pre-clip gradient norm")
    axes[1].legend(frameon=False, loc="lower right")
    label_panels(axes)
    writer.save(fig, "process_q1_optimization_schedule", "process", "Expose the actual warmup, learning-rate and optimization load of the paired pilot.", all_rows,
                [root / "config.json"], "Three separate epoch panels; no dual y-axis", "No causal claim from schedule/gradient correlation; original data split unchanged.")


def result_figures(root, writer):
    directory = root / "results" / "evaluation"
    loc = rows(directory / "localization_summary.csv")
    ungated = [row for row in loc if row["name"] in PRIMARY and row["gate"] == "ungated"]
    if len(ungated) != 12:
        raise RuntimeError("Expected three primary models x four maps")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.3), sharey=True)
    for ax, metric in zip(axes, ("precision", "recall", "f1")):
        values = np.asarray([[100 * float(next(row[metric] for row in ungated if row["name"] == name and row["map"] == key)) for key in MAPS] for name in PRIMARY])
        ax.imshow(values, vmin=0, vmax=100, cmap="cividis", aspect="auto")
        for y in range(3):
            for x in range(4):
                ax.text(x, y, f"{values[y,x]:.1f}", ha="center", va="center", color="white" if values[y,x] < 50 else "black", fontsize=8)
        ax.set(xticks=range(4), xticklabels=MAP_LABELS, yticks=range(3), yticklabels=[LABELS[name] for name in PRIMARY])
        ax.tick_params(axis="x", rotation=45)
        ax.set_title(metric.title() + " (%)")
    scalar = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 100), cmap="cividis")
    fig.colorbar(scalar, ax=axes.ravel().tolist(), fraction=.025, pad=.02, label="Metric (%)")
    writer.save(fig, "result_q1_localization_metrics", "result", "Compare all four localization maps with fixed protocol on the same 39 images/45 boxes.", ungated,
                [directory / "localization_summary.csv"], "Annotated metric heatmaps, same 0-100% scale", "Fixed vortex class1, ungated; threshold .2, all8-connected components, IoU>.5, one-to-one. Local diagnostic, not original paper150 or task3 generalization; no significance claim.")

    case_rows = []
    case_by_name = {}
    for name in PRIMARY:
        per_image = rows(directory / name / "localization" / "per_image.csv")
        subset = [row for row in per_image if row["map"] == "M3_PSA_x_SAF" and row["gate"] == "ungated"]
        if len(subset) != 39:
            raise RuntimeError("Incomplete per-image localization distribution")
        case_by_name[name] = {row["id"]: row for row in subset}
        case_rows += [dict(name=name, **row) for row in subset]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for ax, metric in zip(axes, ("fp", "fn")):
        for index, name in enumerate(PRIMARY):
            group = sorted(case_by_name[name].values(), key=lambda row: row["id"])
            jitter = np.linspace(-.18, .18, len(group))
            marker = ("s", "o", "^")[index]
            ax.scatter(index + jitter, [int(row[metric]) for row in group], color=COLORS[name], marker=marker, s=17, alpha=.65)
            ax.hlines(np.median([int(row[metric]) for row in group]), index - .26, index + .26, colors="black", linewidth=1.5)
        ax.set(xticks=range(3), xticklabels=["Source", "Baseline", "Geometry"], ylabel="Per-image " + metric.upper() + " count", ylim=(-.3, None))
        ax.set_title("False positives" if metric == "fp" else "Missed GT boxes")
    writer.save(fig, "result_q1_per_image_errors", "result", "Expose the spread and outliers of fusion-map false candidates and missed boxes rather than only a pooled score.", case_rows,
                [directory / name / "localization" / "per_image.csv" for name in PRIMARY], "All39 per-image count points per model; black line is median", "Fusion PSAxSAF only, fixed protocol; repeated images/augmented relations are not independent replicates; jitter uses ID order and no random sampling.")

    classification = rows(directory / "classification_summary.csv")
    predictions = {name: read_json(directory / name / "classification" / "predictions.json") for name in PRIMARY}
    if any(len(group) != 1095 for group in predictions.values()):
        raise RuntimeError("Classification coverage incomplete")
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1, 1, 1, 1.1]})
    raw_counts, matrices = [], []
    for ax, name in zip(axes[:3], PRIMARY):
        group = predictions[name]
        matrix = np.zeros((2, 2), dtype=int)
        for row in group:
            matrix[int(row["label"]), int(row["pred_cls"])] += 1
        matrices.append(matrix)
        rates = 100 * matrix / matrix.sum(axis=1, keepdims=True)
        ax.imshow(rates, vmin=0, vmax=100, cmap="cividis")
        for y in range(2):
            for x in range(2):
                ax.text(x, y, f"{matrix[y,x]}\n{rates[y,x]:.1f}%", ha="center", va="center", fontsize=7,
                        color="white" if rates[y,x] < 50 else "black")
        ax.set(xticks=[0, 1], yticks=[0, 1], xlabel="Predicted class", ylabel="True class")
        ax.set_title(LABELS[name], fontsize=8)
    source = {row["id"]: row for row in predictions["source"]}
    left = {row["id"]: row for row in predictions["baseline_final"]}
    right = {row["id"]: row for row in predictions["geometry_final"]}
    if set(left) != set(right) or set(left) != set(source):
        raise RuntimeError("Paired classification IDs differ")
    paired = np.zeros((2, 2), dtype=int)
    for identifier in sorted(left):
        a, b = left[identifier], right[identifier]
        if a["label"] != b["label"] or a["label"] != source[identifier]["label"]:
            raise RuntimeError("Paired classification labels differ")
        i, j = int(a["pred_cls"] == a["label"]), int(b["pred_cls"] == b["label"])
        paired[i, j] += 1
        raw_counts.append(dict(id=identifier, label=a["label"], source_pred=source[identifier]["pred_cls"], baseline_pred=a["pred_cls"], geometry_pred=b["pred_cls"],
                               baseline_correct=i, geometry_correct=j))
    axes[3].imshow(paired, vmin=0, vmax=1095, cmap="cividis")
    for y in range(2):
        for x in range(2):
            axes[3].text(x, y, str(paired[y,x]), ha="center", va="center", color="white" if paired[y,x] < 547 else "black")
    axes[3].set(xticks=[0, 1], xticklabels=["Wrong", "Right"], yticks=[0, 1], yticklabels=["Wrong", "Right"],
                xlabel="Geometry", ylabel="Baseline")
    axes[3].set_title("Paired correctness", fontsize=8)
    writer.save(fig, "result_q1_classification_paired", "result", "Separate classification performance from localization and show paired changed decisions.", raw_counts,
                [directory / "classification_summary.csv"] + [directory / name / "classification" / "predictions.json" for name in PRIMARY],
                "Three row-normalized confusion matrices with absolute counts + paired-correctness count matrix", "n=1095 unchanged validation images per model; percentages are within true class, the last panel shows raw counts. No significance claim; same-source risk retained.")
    return classification, loc, rows(directory / "strong_arc_negative_summary.csv")


def flow_figure(root, writer):
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.set(xlim=(0, 10), ylim=(0, 6.3)); ax.axis("off")
    definitions = [
        ("input", 0.15, 4.5, 2.0, .85, "Original 440px image\nExisting image label", True),
        ("hints", 2.8, 4.5, 2.3, .85, "Detached ridge / axial\ncoherence / bending", False),
        ("patch", 0.15, 2.5, 2.0, .85, "Original patch tokens\n+ soft geometry adapter", False),
        ("ppcam", 2.8, 2.5, 2.3, .85, "Spatial + channel blocks\n+ local soft logit bias", False),
        ("head", 5.75, 2.5, 1.8, .85, "Image classifier\n+ geometry head", False),
        ("loss", 5.75, 4.5, 1.8, .85, "Image-label CE\n+ geometry aux loss", False),
        ("map", 8.0, 2.5, 1.8, .85, "SAF / SA / PSA\nFour fixed map outputs", False),
        ("output", 5.75, .45, 4.05, .95, "Paired final-epoch12 comparison\n1095 class images; 39 images / 45 boxes\n40 image-level strong-arc negatives", True)]
    nodes = {}
    for key, x, y, width, height, text, rounded in definitions:
        patch = FancyBboxPatch((x, y), width, height, boxstyle="round,pad=.03" if rounded else "square,pad=.03",
                               facecolor="#F4F4F4", edgecolor="#444444", linewidth=.9)
        ax.add_patch(patch); ax.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=8)
        nodes[key] = (x, y, width, height)
    links = [("input", "hints", "right"), ("input", "patch", "down"), ("hints", "patch", "down"), ("hints", "ppcam", "down"),
             ("patch", "ppcam", "right"), ("ppcam", "head", "right"), ("head", "loss", "up"),
             ("hints", "loss", "right"), ("head", "map", "right"), ("map", "output", "down")]
    source_rows = []
    for left, right, direction in links:
        x, y, w, h = nodes[left]; xx, yy, ww, hh = nodes[right]
        if direction == "right":
            start, end = (x + w + .06, y + h / 2), (xx - .06, yy + hh / 2)
        elif direction == "down":
            start, end = (x + w / 2, y - .06), (xx + ww / 2, yy + hh + .06)
        else:
            start, end = (x + w / 2, y + h + .06), (xx + ww / 2, yy - .06)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, linewidth=1, color="#444444"))
        source_rows.append(dict(source=left, target=right, implemented_in="geometry_model.py / run_experiment.py / evaluate_geometry.py"))
    ax.text(.2, .7, "Baseline: geometry strength = 0; no auxiliary objective\nGeometry adapter/bias epochs 1-3: 0, 0.25, 0.5\nAuxiliary weight = 0.1 from epoch 1\nImage-derived hints; no time sequence", fontsize=7.5, va="bottom")
    writer.save(fig, "flow_overall_model", "flow", "Show implemented data flow and the paired baseline, without implying automatic geometry equals vortex truth.", source_rows,
                [root / "code" / name for name in ("geometry_features.py", "geometry_model.py", "run_experiment.py", "evaluate_geometry.py")],
                "Code-derived method flow; not counted toward raw/process/result quotas", "The drawing summarizes actual implementation; no temporal branch, no new spatial labels, and no model/parameter selection on localization annotations.")


def markdown_report(root, classification, loc, negatives, entries):
    directory = root / "results" / "evaluation"
    lines = ["# 几何引导 PPCAM 单种子配对微调报告", "",
             "本试验检验：在PPCAM局部—整体耦合框架中引入自动弧线几何提示后，固定协议下的定位结果是否变化。它是同一已训练权重起点、seed2026、每方案12轮微调的先导试验，不能作为从零复现、多种子稳定性或保证改善的证据。", "",
             "## 预先固定的比较", "",
             "主比较：source（原始第96轮best权重）、baseline_final（普通配对微调第12轮）、geometry_final（几何引导微调第12轮）。两微调方案初始状态、样本顺序、增强计划、学习率和12轮终点配对；不根据定位标注选择模型。", "",
             "次要best权重仅按验证分类准确率选择，包含epoch0，准确率相同保留较早轮。它不代替第12轮主结果，也未额外扫描best定位。详见results/evaluation/best_secondary.json。", "",
             "geometry_prior_off用同一个geometry_final权重关闭几何注入和注意力先验，属于机制诊断。训练期间改变的其他权重仍然保留，它不等于重新训练的baseline。", "",
             "几何方案的辅助loss外部权重自epoch1即为0.1；只有输入适配器与注意力bias的注入强度在epoch1/2/3按0/0.25/0.5升高，之后保持0.5，不能把该设置描述为辅助loss也从零warmup。", "",
             "## 分类结果", "", "| 权重 | 图数 | 正确数 | 准确率 | 涡旋分类F1 |", "|---|---:|---:|---:|---:|"]
    for row in classification:
        lines.append(f"| {row['name']} | {row['image_count']} | {row['correct_count']} | {float(row['accuracy']):.2%} | {float(row['vortex_f1']):.2%} |")
    lines += ["", "分类F1是整图二分类指标，与框定位F1不同。现有train4380/val1095划分保持不变，按用户要求未处理同源样本泄漏，因此以上不是独立数据泛化证据。", "",
              "## 定位主结果：固定涡旋类、无分类门控", "", "| 权重 | 地图 | P | R | F1 | TP/FP/FN |", "|---|---|---:|---:|---:|---:|"]
    for row in loc:
        if row["name"] in PRIMARY and row["gate"] == "ungated":
            lines.append(f"| {row['name']} | {row['map']} | {float(row['precision']):.2%} | {float(row['recall']):.2%} | {float(row['f1']):.2%} | {row['tp']}/{row['fp']}/{row['fn']} |")
    lines += ["", "39图45框是本地诊断集合，不是论文原150图，不是任务3泛化测试。固定阈值0.2、8连通全部候选、最小面积1、IoU严格大于0.5、一对一匹配。未以此集合挑超参数、轮次或阈值。门控及geometry_prior_off完整数字保存在localization_summary.csv，不能与主结果混用。", "",
              "## 强弧负图诊断", "", "40图沿用已有AI视觉筛选的无涡旋类清单，非专家空间标注。下表报告无分类门控的候选误报；无目标集合的定位召回率/F1未定义，源文件为null。", "",
              "| 权重 | 地图 | FP/图 | 空预测率 | 分类误报率 |", "|---|---|---:|---:|---:|"]
    for row in negatives:
        if row["gate"] == "ungated":
            lines.append(f"| {row['name']} | {row['map']} | {float(row['fp_per_image']):.3f} | {float(row['empty_prediction_rate']):.2%} | {float(row['classifier_fpr']):.2%} |")
    lines += ["", "每图minmax会将非恒定负图的最高响应归一化为1，因此热图不是目标存在概率。", "", "## 方法和结论边界", "",
              "自动提示由原图Hessian脊线、双角轴向方向、相干性和局部弯曲计算，描述所有弧线；不是涡旋掩膜、不是人工空间真值，也不计算等离子体物理涡量。双侧峰值支持与梯度中心性提供软衰减，压低部分台阶/裁剪边响应，没有按FOV或矩形位置设置强制mask。固定尺度/响应强度可能遗漏暗弱、宽弧或交叉结构，边界反射和矩形角点仍可能制造局部伪响应，不能声称彻底消除裁剪线索。", "",
              "本次为单帧试验，没有真实时序输入，不能声称学习了演变。辅助loss下降只能证明拟合自动提示，不能独立证明学会涡旋特征或消除shortcut。应结合配对误报/漏报、预选6图、原图几何提示和geometry_prior_off共同判断，不作单seed显著性结论。", "",
              "## 图表及复核", "",
              "图源CSV位于reports/source_data；原始图像plate另有无损NPZ数组。raw几何EDA为路径分层固定选择64图（每split/class16），4幅结构示例也在模型推理前固定。模型对照6图由evaluate_geometry独立预选，与raw4图用途不同。", "",
              "所有正式图为600dpi PNG、嵌入TrueType的PDF、含可编辑文本SVG；原始图片/几何图层和热力图的栅格嵌入是明确的图像材料例外。彩色/灰度150dpi预览在reports/visual_review，严格绑定文件哈希。程序导出与布局检查不能代替实际逐图读图。当前实际读图状态为pending，最终验收需另外保存逐项结论和哈希。", ""]
    for index, item in enumerate(entries, 1):
        lines += [f"图{index}：{item['stem']}（{item['category']}；q1）。", "", f"![{item['stem']}](../figures/{item['stem']}.png)", ""]
    (root / "reports" / "几何引导PPCAM报告.md").write_text("\n".join(lines), encoding="utf-8")


def report(experiment_root=ROOT, raw_only=False):
    root = Path(experiment_root).resolve()
    if root != ROOT:
        raise ValueError("All outputs must stay inside this script's independent experiment folder")
    setup_style()
    config = read_json(root / "config.json")
    writer = FigureWriter(root)
    # Source inputs are hashed before and after this CPU-only rendering pass.
    source_paths = [root / "config.json", root / "results" / "input_manifest.csv"] + sorted((root / "code").glob("*.py"))
    if not raw_only:
        completion = read_json(root / "results" / "evaluation" / "completion.json")
        if not completion.get("source_and_input_signatures_rechecked") or not completion.get("strict_reload") or completion.get("nonfinite_results") != 0:
            raise RuntimeError("Complete verified numerical evaluation required before final report")
        for arm in ("baseline", "geometry"):
            status = read_json(root / "results" / "training" / arm / "run_status.json")
            if status["status"] != "completed" or int(status["completed_epoch"]) != 12:
                raise RuntimeError("Full paired12-epoch training required")
        source_paths += sorted((root / "results" / "evaluation").rglob("*.csv"))
        source_paths += sorted((root / "results" / "evaluation").rglob("predictions.json"))
        source_paths += [root / "results" / "evaluation" / "completion.json", root / "results" / "evaluation" / "best_secondary.json"]
        source_paths += [root / "results" / "training" / arm / "epoch_metrics.csv" for arm in ("baseline", "geometry")]
    input_hashes = {str(path): sha(path) for path in source_paths}
    prepare_raw(root, writer)
    if not raw_only:
        training_figures(root, writer, config)
        classification, loc, negatives = result_figures(root, writer)
    flow_figure(root, writer)
    if not raw_only:
        markdown_report(root, classification, loc, negatives, writer.entries)
    if {path: sha(path) for path in input_hashes} != input_hashes:
        raise RuntimeError("Rendering changed or raced a numerical input")
    counts = dict(Counter(item["category"] for item in writer.entries))
    if not raw_only and counts != {"raw": 3, "process": 3, "result": 3, "flow": 1}:
        raise RuntimeError("Logical figure coverage mismatch: " + str(counts))
    write_json(root / "reports" / "figure_contracts.json", writer.contracts)
    write_json(root / "reports" / "data_profile.json", writer.eda)
    write_json(root / "reports" / "figure_manifest.json", writer.entries)
    pending = dict(status="pending_actual_color_and_grayscale_read", checklist=QA_ITEMS,
                   entries=writer.entries, warning="Programmatic checks do not constitute actual visual review")
    write_json(root / "reports" / "visual_review" / "review_pending.json", pending)
    outcome = dict(status="raw_preview_complete_pending_visual_qa" if raw_only else "rendering_complete_pending_actual_visual_qa",
                   at=datetime.now(timezone.utc).isoformat(), cpu_only=True, model_inference=False,
                   raw_only=bool(raw_only), logical_figure_counts=counts, question_coverage=["q1"],
                   source_signatures=input_hashes, report_script_sha256=sha(Path(__file__)),
                   read_or_render_errors=[], actual_visual_review="pending", requires_actual_visual_qa=True,
                   figure_manifest_sha256=sha(root / "reports" / "figure_manifest.json"))
    write_json(root / "reports" / "report_status.json", outcome)
    print(json.dumps(outcome, ensure_ascii=False), flush=True)
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, default=ROOT)
    parser.add_argument("--raw-only", action="store_true", help="Render only fixed raw-image EDA and code-derived flow before training")
    args = parser.parse_args()
    report(args.experiment_root, raw_only=args.raw_only)


if __name__ == "__main__":
    main()
