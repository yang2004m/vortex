"""CPU-only, provenance-bound scientific figures for the morphology screen.

API: ``report(root, raw_only=False)``; CLI: ``--root PATH [--raw-only]``.
This module reads completed experiment outputs and original pixels. It never
loads weights, performs inference, chooses candidates, or chooses alpha. Missing
outputs remain explicitly pending. Programmatic layout checks are not visual QA.

q1 is the single question "spatial morphology comparison and internal review".
The figure contracts are generated before each figure is exported and retained
in reports/figure_contracts.json and reports/figure_contracts.md. Each logical
figure has an exact source CSV, input SHA256s, editable SVG, TrueType PDF, PNG,
and color/grayscale previews. Original 4380/1095 classification splits and the
historically observed 39-image localization set are not independent blind tests.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / "reports/matplotlib_cache"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SKILL = Path(r"C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts")
ARMS = ("baseline", "highres", "dsconv", "c4", "graph", "ridge_bce", "cldice", "dino")
MAPS = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
MAP_LABELS = ("SAF", "SA x SAF", "PSA", "PSA x SAF")
COLORS = dict(zip(ARMS, ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#882255", "#332288")))
LABELS = dict(source="Source", baseline="Baseline", highres="High resolution", dsconv="DSConv adapter",
              c4="C4 adapter", graph="Grid graph", ridge_bce="Ridge BCE", cldice="Ridge clDice", dino="DINOv2 adapter")
HISTORY = "All 39 historical images were previously observed; internal review, not independent blind testing."
PRIMARY = "Fixed class 1, ungated M3; map >= 0.2; IoU > 0.5; pooled box F1."
SELECTION_NOTE = ("Executed contract: stage1 seed2026 development metrics lock up to two qualified candidates, "
    "or one explicitly unqualified fallback. Highres is compared with baseline; the other adaptations with both baseline and highres. "
    "Ranking uses unrounded development F1 descending, TP descending, negative FP/image ascending, total parameter count ascending, "
    "then arm name ascending. The first locked candidate is the seed2026 mechanism diagnostic object. "
    "The three seeds provide descriptive stability review; no three-seed eligibility threshold, second candidate selection, or diagnostic-object reselection is implemented.")
QA_ITEMS = ("glyphs", "cropping", "text overlap", "panel alignment", "panel spacing",
            "color and grayscale separation", "data coverage", "cross-panel scales")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def array_sha(array):
    value = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(str(value.shape).encode("ascii"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".report.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, records):
    records = list(records)
    if not records:
        raise ValueError("Refusing empty figure source table: " + str(path))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in records for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False, allow_nan=False)
                             if isinstance(value, (dict, list, tuple)) else value for key, value in row.items()})


def numeric(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite figure value")
    return number


def profile(records):
    """Transparent EDA of the actual plotting table; no inferred observations."""
    result = dict(rows=len(records), columns={})
    fields = list(dict.fromkeys(key for row in records for key in row))
    for key in fields:
        present = [row[key] for row in records if row.get(key) not in (None, "")]
        column = dict(n_present=len(present), n_missing=len(records) - len(present))
        try:
            values = np.asarray([numeric(value) for value in present], dtype=float)
        except (ValueError, TypeError):
            column.update(type="categorical_or_structured", unique=len({str(value) for value in present}))
        else:
            column.update(type="numeric", unique=len(np.unique(values)))
            if len(values):
                q1, q3 = np.quantile(values, [.25, .75])
                iqr, sd = q3 - q1, float(values.std())
                column.update(min=float(values.min()), max=float(values.max()), mean=float(values.mean()),
                              median=float(np.median(values)), std_population=sd,
                              quartile_25=float(q1), quartile_75=float(q3),
                              tukey_outlier_count=int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()),
                              population_skew=float(np.mean(((values - values.mean()) / sd) ** 3)) if sd else None)
        result["columns"][key] = column
    for key in ("split", "class_id", "arm", "seed", "fold", "map", "stage"):
        if key in fields:
            result[key + "_counts"] = dict(Counter(str(row.get(key)) for row in records))
    return result


def import_skill(filename, name):
    path = SKILL / filename
    if not path.exists():
        raise FileNotFoundError("Required scientific figure helper: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def setup_style():
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.labelsize": 8,
                         "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "svg.fonttype": "none", "axes.spines.top": False,
                         "axes.spines.right": False, "figure.constrained_layout.use": True,
                         "savefig.facecolor": "white"})


def panel_labels(axes):
    for index, ax in enumerate(np.asarray(axes).ravel()):
        ax.set_title(chr(97 + index), loc="left", weight="bold", pad=7)


class FigureWriter:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.figures = self.root / "figures"
        self.preview = self.root / "reports/visual_review"
        self.sources = self.root / "reports/source_data"
        for path in (self.figures, self.preview, self.sources):
            path.mkdir(parents=True, exist_ok=True)
        self.exporter = import_skill("export_figure.py", "morphology_figure_export")
        self.qa = import_skill("visual_qa.py", "morphology_layout_gate")
        self.entries, self.contracts, self.eda, self.pending = [], [], {}, []

    def defer(self, stem, reason):
        self.pending.append(dict(stem=stem, reason=reason))
        print("Pending " + stem + ": " + reason, flush=True)

    def save(self, fig, stem, category, claim, records, sources, chart, caveat="", dpi=600):
        records, sources = list(records), list(dict.fromkeys(Path(path).resolve() for path in sources))
        table = self.sources / (stem + ".csv")
        write_csv(table, records)
        self.eda[stem] = profile(records)
        contract = dict(stem=stem, question="q1", question_text="空间形态比较与内部复核", category=category,
                        core_claim=claim, evidence_chain=chart, layout="image plate" if category == "case" else "simple quantitative panels",
                        backend="Matplotlib", final_size_inches=[float(value) for value in fig.get_size_inches()],
                        publication=f"Arial 7-9pt; {dpi}dpi PNG; TrueType PDF; editable SVG; 150dpi color/grayscale preview",
                        statistical_unit="image for classification; box for pooled localization F1; training seed shown individually",
                        uncertainty="No inferential CI or significance claim; seed values are individual observations, not independent cohorts.",
                        source_csv=str(table), source_paths=[str(path) for path in sources], caveat=caveat)
        self.contracts.append(contract)
        write_json(self.root / "reports/figure_contracts.json", self.contracts)
        issues = self.qa.audit_layout(fig)
        if any(level == "FAIL" for level, _ in issues):
            plt.close(fig)
            raise RuntimeError("Figure layout/glyph failure: " + stem + repr(issues))
        dimensions = tuple(fig.get_size_inches())
        fig.set_dpi(dpi)
        outputs = [Path(path) for path in self.exporter.export_figure(fig, str(self.figures / stem),
            formats=["png", "pdf", "svg"], dpi=dpi, size_inches=dimensions,
            tight=False, pad_inches=0, grayscale_preview=False)]
        color = self.preview / (stem + ".png")
        gray = self.preview / (stem + "_grayscale.png")
        fig.savefig(color, dpi=150, facecolor="white")
        with Image.open(color) as image:
            image.convert("L").save(gray, dpi=(150, 150))
        plt.close(fig)
        with Image.open(self.figures / (stem + ".png")) as image:
            if min(image.info.get("dpi", [0, 0])) < dpi - 1:
                raise RuntimeError("Missing requested PNG dpi metadata: " + stem)
            pixels = list(image.size)
        if "<text" not in (self.figures / (stem + ".svg")).read_text(encoding="utf-8"):
            raise RuntimeError("Editable SVG text missing: " + stem)
        pdf_bytes = (self.figures / (stem + ".pdf")).read_bytes()
        if b"/CIDFontType2" not in pdf_bytes or b"/Subtype /Type3" in pdf_bytes:
            raise RuntimeError("TrueType PDF font subtype verification failed: " + stem)
        self.entries.append(dict(stem=stem, category=category, question="q1", chart=chart,
            source_csv=str(table), source_csv_sha256=sha(table),
            source_files=[dict(path=str(path), sha256=sha(path)) for path in sources],
            controlled_exporter=dict(path=str(SKILL / "export_figure.py"), sha256=sha(SKILL / "export_figure.py")),
            files=[dict(path=str(path), sha256=sha(path)) for path in outputs],
            color_preview=str(color), color_preview_sha256=sha(color), grayscale_preview=str(gray),
            grayscale_preview_sha256=sha(gray), png_dimensions=pixels, dpi=dpi,
            pdf_truetype_subtype_verified=True,
            layout_issues=issues, actual_visual_review="pending"))
        print("Rendered " + stem, flush=True)


def sample_records(manifest, count=16):
    selected = []
    for split in ("train", "val"):
        for label in (0, 1):
            group = sorted([row for row in manifest if row["split"] == split and int(row["class_id"]) == label],
                           key=lambda row: row["relative_path"].casefold())
            if len(group) < count:
                raise RuntimeError("Insufficient fixed EDA stratum")
            selected.extend(group[round(index * (len(group) - 1) / (count - 1))] for index in range(count))
    return selected


def prepare_raw(root, writer):
    manifest_path = root / "results/input_manifest.csv"
    manifest = read_csv(manifest_path)
    if len(manifest) != 5475 or Counter(row["split"] for row in manifest) != {"train": 4380, "val": 1095}:
        raise RuntimeError("Original 4380/1095 classification split changed")
    counts = [dict(split=split, class_id=label, image_count=sum(row["split"] == split and int(row["class_id"]) == label for row in manifest))
              for split in ("train", "val") for label in (0, 1)]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    bars = ax.barh(np.arange(4), [row["image_count"] for row in counts],
                   color=["#999999", "#0072B2"] * 2, hatch=["//", "", "//", ""], height=.65)
    ax.set_yticks(range(4), [row["split"].title() + " / class " + str(row["class_id"]) for row in counts])
    ax.invert_yaxis(); ax.set_xlabel("Image count (unchanged split)")
    ax.set_xlim(0, max(row["image_count"] for row in counts) * 1.14)
    for bar, row in zip(bars, counts):
        ax.text(bar.get_width() + 18, bar.get_y() + bar.get_height()/2, str(row["image_count"]), va="center")
    writer.save(fig, "raw_q1_split_counts", "raw", "The comparison preserves the original classification counts.",
                counts, [manifest_path], "Horizontal count bars; counts are not replicated estimates.",
                "Known same-source train/validation overlap is retained; no leakage correction.")

    selected = sample_records(manifest)
    selected_path = root / "reports/raw_preregistered_selection.json"
    selection = dict(rule="16 uniform filename-order indices per original split/class; no model outputs used", records=selected)
    if selected_path.exists() and read_json(selected_path) != selection:
        raise RuntimeError("Frozen raw EDA selection changed")
    write_json(selected_path, selection)
    intensity = []
    source_paths = []
    for row in selected:
        path = Path(row["absolute_path"])
        if sha(path) != row["sha256"]:
            raise RuntimeError("Raw image SHA256 changed: " + str(path))
        with Image.open(path) as image:
            pixels = np.asarray(image.convert("L"), dtype=float) / 255
        intensity.append(dict(split=row["split"], class_id=int(row["class_id"]), path=str(path), sha256=row["sha256"],
                              mean_intensity=float(pixels.mean()), intensity_sd=float(pixels.std()),
                              width=pixels.shape[1], height=pixels.shape[0]))
        source_paths.append(path)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for ax, field, xlabel in zip(axes, ("mean_intensity", "intensity_sd"), ("Per-image mean intensity [0, 1]", "Per-image intensity SD [0, 1]")):
        maximum = max(row[field] for row in intensity)
        bins = np.linspace(0, max(maximum * 1.03, .05), 11)
        for label, color, hatch in ((0, "#777777", "//"), (1, "#0072B2", "")):
            ax.hist([row[field] for row in intensity if row["class_id"] == label], bins=bins,
                    histtype="step", color=color, lw=1.4, hatch=hatch, label="Class " + str(label) + " (n=32)")
        ax.set_xlabel(xlabel); ax.set_ylabel("Image count"); ax.set_ylim(bottom=0)
    axes[0].legend(frameon=False, loc="upper right")
    panel_labels(axes)
    writer.save(fig, "raw_q1_intensity_distribution", "raw", "A fixed balanced illustration subset exposes input brightness variation.",
                intensity, [manifest_path, selected_path, *source_paths], "Two descriptive histograms; 64 fixed images, 32 per class.",
                "Illustration subset only, balanced by construction; brightness is not a vortex annotation.")

    folds_path, inputs_path = root / "protocol/folds.json", root / "results/evaluation/input_manifest.json"
    if not folds_path.exists() or not inputs_path.exists():
        writer.defer("raw_q1_box_geometry", "Frozen localization folds/input manifest missing")
        return
    folds = read_json(folds_path)
    group_counts = {fold: (sum(row["fold"] == fold for row in folds["per_image"]),
                          sum(row["box_count"] for row in folds["per_image"] if row["fold"] == fold))
                    for fold in ("development", "confirmation")}
    if group_counts != {"development": (27, 32), "confirmation": (12, 13)}:
        raise RuntimeError("Expected frozen development27/32 and confirmation12/13")
    lookup = {row["case_id"]: row for row in folds["per_image"]}
    box_rows, box_paths = [], []
    for record in read_json(inputs_path):
        if record["group"] != "localization":
            continue
        path = Path(record["path"])
        if sha(path) != record["sha256"]:
            raise RuntimeError("Localization source image changed")
        with Image.open(path) as image:
            width, height = image.size
        for index, box in enumerate(record["boxes"]):
            x0, y0, x1, y1 = [numeric(value) for value in box]
            bw, bh = x1 - x0, y1 - y0
            if min(bw, bh) <= 0 or min(x0, y0) < 0 or x1 > width or y1 > height:
                raise RuntimeError("Invalid source localization box")
            box_rows.append(dict(id=record["id"], fold=lookup[record["id"]]["fold"], box_index=index,
                                 path=str(path), source_width=width, source_height=height, box=list(box),
                                 area_fraction=bw * bh / (width * height), aspect_ratio=bw / bh))
        box_paths.append(path)
    if len(box_rows) != 45:
        raise RuntimeError("Expected exactly45 accepted historical GT boxes")
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    for fold, marker, color in (("development", "o", "#0072B2"), ("confirmation", "s", "#D55E00")):
        group = [row for row in box_rows if row["fold"] == fold]
        ax.scatter([row["area_fraction"] for row in group], [row["aspect_ratio"] for row in group],
                   marker=marker, color=color, s=24, alpha=.8, label=fold.title() + " / " + str(len(group)) + " boxes")
    ax.set_xlabel("GT box area / source image area"); ax.set_ylabel("GT box width / height")
    ax.set_xlim(left=0); ax.set_ylim(bottom=0); ax.legend(frameon=False)
    writer.save(fig, "raw_q1_box_geometry", "raw", "The historical date folds contain varied box extent and aspect ratio.",
                box_rows, [folds_path, inputs_path, *box_paths], "Scatter of all45 accepted boxes; date-fold marker redundancy.", HISTORY)


def result_list(path):
    value = read_json(path)
    if isinstance(value, list):
        return value
    for key in ("results", "evaluations", "items", "records"):
        if isinstance(value.get(key), list):
            return value[key]
    raise ValueError("Summary must contain an explicit completed result list: " + str(path))


def arm_key(result):
    return "source" if result.get("source_checkpoint") is True or str(result.get("name", "")).lower() == "source" else result["arm"]


def metric(result, fold="development", map_name=MAPS[-1], gate="ungated", negative=False):
    rows = result["negative_summaries" if negative else "localization_summaries"]
    found = [row for row in rows if row["map"] == map_name and row["gate"] == gate
             and row["fold"] == ("shared_guardrail" if negative else fold)]
    if len(found) != 1:
        raise RuntimeError("Missing or duplicate explicit map/gate/fold row")
    row = found[0]
    if row.get("status") == "withheld":
        raise RuntimeError("Refusing to plot withheld localization metrics")
    return row


def validate_result(result):
    if result.get("status") != "complete" or result.get("strict_reload") is not True:
        raise RuntimeError("Reporting requires completed, strictly reloaded evaluation")
    if len(result["localization_summaries"]) != 24 or len(result["negative_summaries"]) != 8:
        raise RuntimeError("Expected four maps x two gates x three folds plus eight negative rows")
    if int(result["classification"]["image_count"]) != 1095:
        raise RuntimeError("Changed classification validation count")
    path = Path(result["paths"]["result"])
    # The runner annotates the mechanism summary with a convenience strength;
    # the authoritative result remains unchanged and the override lives in its
    # identity. Accept only this explicit extra field, never arbitrary mutation.
    stored = read_json(path) if path.exists() else None
    stripped = {key: value for key, value in result.items() if key != "mechanism_strength"}
    if stored != stripped:
        raise RuntimeError("Summary result differs from underlying evaluation artifact")
    if "mechanism_strength" in result:
        identity = read_json(result["paths"]["identity"])
        if result["mechanism_strength"] != identity.get("strength_override"):
            raise RuntimeError("Mechanism summary strength differs from frozen identity")


def result_sources(results, summary_paths):
    paths = [*summary_paths]
    for result in results:
        paths += [Path(result["paths"][key]) for key in ("result", "identity", "classification", "localization", "negative")]
    return list(dict.fromkeys(paths))


def flatten_results(results):
    records = []
    for result in results:
        for row in result["localization_summaries"]:
            negative = metric(result, map_name=row["map"], gate=row["gate"], negative=True)
            records.append(dict(arm=arm_key(result), seed=result["seed"], stage=result["stage"],
                checkpoint_sha256=result["checkpoint_sha256"], parameter_count=result["parameter_count"],
                classification_accuracy=result["classification"]["accuracy"],
                negative_fp_per_image=negative["fp_per_image"], negative_candidate_count=negative["candidate_count"],
                **{key: value for key, value in row.items() if key not in {"arm", "seed", "stage"}}))
    return records


def md_link(path, label=None):
    path = Path(path).resolve()
    return "[" + (label or path.name) + "](<" + path.as_posix() + ">)"


def md_table(headers, rows):
    def cell(value):
        if value is None or value == "":
            return "pending"
        if isinstance(value, (float, np.floating)):
            return f"{numeric(value):.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *["| " + " | ".join(cell(value) for value in row) + " |" for row in rows], ""]


def training_cost(root, arm, seed):
    if arm == "source":
        return dict(status="not_trained_in_this_round", completed_epochs=0, training_seconds=None, path=None)
    stage = "screen" if int(seed) == 2026 else "confirmation"
    path = root / "results/training" / stage / arm / ("seed_" + str(seed)) / "epoch_metrics.csv"
    if not path.exists():
        return dict(status="pending", completed_epochs=0, training_seconds=None, path=None)
    records = read_csv(path)
    epochs = [int(row["epoch"]) for row in records]
    if len(epochs) != len(set(epochs)) or set(epochs) - set(range(1, 13)):
        raise RuntimeError("Invalid epoch coverage in training cost source")
    if any(row["arm"] != arm or int(row["seed"]) != int(seed) or row["stage"] != stage for row in records):
        raise RuntimeError("Training cost identity changed")
    durations = [numeric(row["duration_seconds"]) for row in records]
    if any(value < 0 for value in durations):
        raise RuntimeError("Negative training duration")
    return dict(status="complete" if set(epochs) == set(range(1, 13)) else "pending",
                completed_epochs=len(epochs), training_seconds=sum(durations), path=str(path))


def summary_rows(root, result, arm, seed, fold, stage):
    cost = training_cost(root, arm, seed)
    base = dict(stage=stage, arm=arm, seed=int(seed), fold=fold, status="pending",
                classification_accuracy=None, classification_vortex_f1=None, classification_vortex_recall=None,
                f1=None, tp=None, fp=None, fn=None, negative_fp_per_image=None,
                parameter_count=None, trainable_parameter_count=None, checkpoint_sha256=None,
                completed_training_epochs=cost["completed_epochs"], training_seconds=cost["training_seconds"],
                training_cost_status=cost["status"], training_metrics_path=cost["path"])
    if result is None:
        return base
    loc, negative = metric(result, fold), metric(result, negative=True)
    return dict(base, status="evaluated", classification_accuracy=result["classification"]["accuracy"],
                classification_vortex_f1=result["classification"]["vortex_f1"],
                classification_vortex_recall=result["classification"]["vortex_recall"],
                **{key: loc[key] for key in ("f1", "tp", "fp", "fn")},
                negative_fp_per_image=negative["fp_per_image"], parameter_count=result["parameter_count"],
                trainable_parameter_count=result["trainable_parameter_count"], checkpoint_sha256=result["checkpoint_sha256"])


def write_comparison_report(root, figure_manifest):
    """Chinese descriptive report; missing planned rows never become outcomes."""
    reports, source_dir = root / "reports", root / "reports/source_data"
    reports.mkdir(parents=True, exist_ok=True); source_dir.mkdir(parents=True, exist_ok=True)
    config_path = root / "config.json"
    config = read_json(config_path) if config_path.exists() else {}
    input_sources, tables = [config_path] if config_path.exists() else [], []
    sets = {}
    for stage in ("screen", "confirmation", "mechanism"):
        path = root / "results" / (stage + "_summary.json")
        values = result_list(path) if path.exists() else []
        for result in values:
            validate_result(result)
            input_sources += [Path(result["paths"]["result"]), Path(result["paths"]["identity"])]
        if path.exists():
            input_sources.append(path)
        sets[stage] = values
    # The source evaluation finishes before the first screen arm; it may be
    # complete while the incrementally written screen summary is still absent.
    if not any(arm_key(result) == "source" for result in sets["screen"]):
        for path in sorted((root / "results/evaluation/source").glob("*/seed_2026/result.json")):
            result = read_json(path)
            if arm_key(result) == "source":
                validate_result(result); sets["screen"].append(result)
                input_sources += [path, Path(result["paths"]["identity"])]
    selection_path = root / "results/selection.json"
    selection = read_json(selection_path) if selection_path.exists() else None
    if selection is not None:
        diagnostic_arm = selected_top(root)
        candidates = list(selection["candidate_arms"])
        input_sources.append(selection_path)
    else:
        diagnostic_arm, candidates = None, []
    retained = list(dict.fromkeys(["baseline", "highres", *candidates]))

    def persist(stem, records):
        path = source_dir / (stem + ".csv")
        write_csv(path, records); tables.append(path)
        return md_link(path)

    def keyed(values):
        result = {}
        for value in values:
            key = (arm_key(value), int(value["seed"]))
            if key in result:
                raise RuntimeError("Duplicate report evaluation identity")
            result[key] = value
        return result

    screen_lookup, confirmation_lookup = keyed(sets["screen"]), keyed(sets["confirmation"])
    screen_rows = [summary_rows(root, screen_lookup.get((arm, 2026)), arm, 2026, "development", "screen")
                   for arm in ("source", *ARMS)]
    screen_link = persist("comparison_screen", screen_rows)
    confirmation_rows = [summary_rows(root, confirmation_lookup.get((arm, seed)), arm, seed, fold, "confirmation")
                         for arm in retained for seed in (2026, 26, 42) for fold in ("development", "confirmation")]
    if ("source", 2026) in confirmation_lookup:
        confirmation_rows += [summary_rows(root, confirmation_lookup[("source", 2026)], "source", 2026, fold, "confirmation")
                              for fold in ("development", "confirmation")]
    confirmation_link = persist("comparison_confirmation_per_seed", confirmation_rows)
    aggregate_rows = []
    measure_fields = ("classification_accuracy", "f1", "tp", "fp", "fn", "negative_fp_per_image")
    for arm in retained:
        for fold in ("development", "confirmation"):
            group = [row for row in confirmation_rows if row["arm"] == arm and row["fold"] == fold and row["status"] == "evaluated"]
            complete = len(group) == 3
            row = dict(arm=arm, fold=fold, available_seeds=len(group), expected_seeds=3, status="complete" if complete else "pending")
            for field in measure_fields:
                values = [numeric(value[field]) for value in group]
                for statistic in ("mean", "min", "max"):
                    row[field + "_" + statistic] = (float({"mean": np.mean, "min": np.min, "max": np.max}[statistic](values)) if complete else None)
            aggregate_rows.append(row)
    aggregate_link = persist("comparison_confirmation_summary", aggregate_rows)
    paired_rows = []
    for arm in retained:
        if arm == "baseline":
            continue
        for reference in (["baseline"] if arm == "highres" else ["baseline", "highres"]):
            for fold in ("development", "confirmation"):
                for seed in (2026, 26, 42):
                    pair = [next(row for row in confirmation_rows if row["arm"] == name and row["fold"] == fold and row["seed"] == seed)
                            for name in (arm, reference)]
                    complete = all(row["status"] == "evaluated" for row in pair)
                    paired_rows.append(dict(arm=arm, reference=reference, seed=seed, fold=fold, status="evaluated" if complete else "pending",
                        **{"delta_" + field: numeric(pair[0][field]) - numeric(pair[1][field]) if complete else None for field in measure_fields}))
    paired_link = persist("comparison_paired_differences", paired_rows)
    # Keep the specific clDice attribution contrast even when ridge_bce was not
    # retained for stage2; an unscheduled comparison never causes extra training.
    cldice_rows = []
    for stage, lookup, seeds, folds in (("screen", screen_lookup, (2026,), ("development",)),
                                        ("confirmation", confirmation_lookup, (2026, 26, 42), ("development", "confirmation"))):
        for seed in seeds:
            for fold in folds:
                values = [lookup.get((arm, seed)) for arm in ("cldice", "ridge_bce")]
                complete = all(value is not None for value in values)
                scheduled = stage == "screen" or {"cldice", "ridge_bce"}.issubset(retained)
                row = dict(stage=stage, seed=seed, fold=fold, arm="cldice", reference="ridge_bce",
                           status="evaluated" if complete else "pending" if scheduled else "not_scheduled_in_locked_plan")
                row.update({"delta_" + field: None for field in measure_fields})
                if complete:
                    pair = [summary_rows(root, value, arm_key(value), seed, fold, stage) for value in values]
                    row.update({"delta_" + field: numeric(pair[0][field]) - numeric(pair[1][field]) for field in measure_fields})
                cldice_rows.append(row)
    cldice_link = persist("comparison_cldice_vs_ridge_bce", cldice_rows)
    mechanism_rows = []
    for alpha in (0, .25, .5, .75):
        matches = []
        for result in sets["mechanism"]:
            identity = read_json(result["paths"]["identity"])
            if identity.get("strength_override") == alpha:
                matches.append(result)
        if len(matches) > 1:
            raise RuntimeError("Duplicate report alpha")
        row = dict(arm=diagnostic_arm, seed=2026, alpha=alpha, status="pending",
                   classification_accuracy=None, development_f1=None, confirmation_f1=None,
                   development_counts=None, confirmation_counts=None, negative_fp_per_image=None, checkpoint_sha256=None)
        if matches:
            result = matches[0]
            if arm_key(result) != diagnostic_arm or int(result["seed"]) != 2026:
                raise RuntimeError("Report mechanism object differs from stage1 lock")
            dev, confirm = metric(result, "development"), metric(result, "confirmation")
            row.update(status="evaluated", classification_accuracy=result["classification"]["accuracy"],
                development_f1=dev["f1"], confirmation_f1=confirm["f1"],
                development_counts=[dev[key] for key in ("tp", "fp", "fn")], confirmation_counts=[confirm[key] for key in ("tp", "fp", "fn")],
                negative_fp_per_image=metric(result, negative=True)["fp_per_image"], checkpoint_sha256=result["checkpoint_sha256"])
        mechanism_rows.append(row)
    mechanism_link = persist("comparison_fixed_mechanism", mechanism_rows)
    if len({row["checkpoint_sha256"] for row in mechanism_rows if row["status"] == "evaluated"}) > 1:
        raise RuntimeError("Report mechanism alphas changed weights")
    all_results = sets["screen"] + sets["confirmation"] + sets["mechanism"]
    all_maps_link = persist("comparison_all_maps_and_gates", flatten_results(all_results)) if all_results else "pending：尚无完整评估结果"
    cost_rows = [dict(arm=arm, seed=seed, **training_cost(root, arm, seed)) for arm in ARMS
                 for seed in ((2026, 26, 42) if arm in retained else (2026,))]
    cost_link = persist("comparison_training_cost", cost_rows)
    for row in cost_rows:
        if row["path"]:
            input_sources.append(Path(row["path"]))
    clauses = [
        "# 空间形态方案对照报告", "", "状态：`pending_actual_P2`。报告由真实落盘结果生成，尚缺的评估、训练、图板或独立质检保持pending。", "",
        "## 比较范围与数据身份", "",
        "本轮是PPCAM的八种弱监督增量适配，共同从同一既有source checkpoint开始；所有主结果固定final epoch12。分类best仅作单列记录，不替代主checkpoint，也未对其定位择优。", "",
        "source checkpoint：" + md_link(config.get("source_checkpoint", root / "pending_source_checkpoint")) + "；SHA256：`" + str(config.get("source_checkpoint_sha256", "pending")) + "`。source历史epoch为96，本轮source不再训练。", "",
        "原分类划分4380训练/1095验证保持不变，既有同源性或泄漏风险没有修复。39幅定位图、45个框已在历史实验中被观察；日期开发折27图32框，内部复核折12图13框。本轮不是独立盲测或外部泛化验证。40张强弧负图为既有AI图像级筛选清单，共用作独立列出的误报护栏，不是专家空间标注，也不加入45框主F1分母。", "",
        "八臂范围：baseline为继续训练对照；highres为受HRNet/FPN启发的轻量多尺度高分辨率分支，未复现原版HRNet；dsconv为独立DSConv模块适配，非完整DSCNet；c4为90°离散C4方向共享模块，非完整escnn或任意旋转等变验证；graph为软网格邻域图，非Relationformer；ridge_bce与cldice使用图像导出脊线伪标签，clDice未得到人工拓扑真值；dino因DINOv3受访问限制而固定使用公开DINOv2 small冻结教师，未比较DINO版本效果择优。", "",
        "## 实际执行的固定选择合同", "",
        "stage1只用seed2026的development结果锁定至多两个合格候选；无合格者仅保留一个排名首位非baseline适配作为未达门槛fallback，不称改善者，也不开始第三轮搜索。highres相对baseline；其他适配同时相对baseline与highres。工程门槛为开发F1绝对增益≥0.02、TP至少多1、40负图FP/图增量≤0.25，不是统计显著性。", "",
        "按未四舍五入的开发F1降序、TP降序、负FP/图升序、**总参数量**升序、arm_name字典序升序决胜。诊断对象在stage1锁定为`candidate_arms[0]`，固定seed2026；三seed只进行稳定性内部复核，没有三seed门槛、二次候选择优或重新选择机制对象。config与runner为实际合同；design_audit.md中的额外三seed建议不表示已实现。", "",
        "新增seed26、42保留baseline/highres和已锁候选，共同从source重新训练12轮；含stage1总训练预算≤192 arm-epochs。固定alpha=0/0.25/0.5/0.75仅使用相同权重诊断，不再训练、不选最优alpha。", "",
        ("当前锁定候选：`" + ", ".join(candidates) + "`；机制对象：`" + str(diagnostic_arm) + "`；fallback_unqualified_candidate=`" + str(selection.get("fallback_unqualified_candidate")) + "`。" if selection else "当前候选与机制对象：pending（stage1选择文件尚未落盘）。"), "",
        "主定位口径：固定涡旋类1、M3_PSA_x_SAF、ungated、每图每map插值后min-max归一化、热图≥0.2、IoU严格>0.5、8连通全部分量、一对一匹配；F1由对应fold内TP/FP/FN微汇总。所有四map及分类门控输出保留，门控同时反映分类行为，不能单独归因于空间模块。", "",
        "## source与八臂stage1结果", "", "数值均为比例或原始计数；pending表示尚无完整final12评估。耗时为已记录epoch的duration_seconds之和（训练及每轮分类验证），不包括全部模型初始化、checkpoint写盘和定位推理，不能当成端到端GPU耗时。", ""]
    clauses += md_table(["臂", "分类Acc", "分类涡旋F1", "dev F1", "TP/FP/FN", "负FP/图", "总/可训参数", "已完成轮/秒", "状态"],
        [[row["arm"], row["classification_accuracy"], row["classification_vortex_f1"], row["f1"],
          "/".join(str(row[key]) for key in ("tp", "fp", "fn")) if row["status"] == "evaluated" else None,
          row["negative_fp_per_image"], str(row["parameter_count"]) + "/" + str(row["trainable_parameter_count"]) if row["status"] == "evaluated" else None,
          "source本轮未训练" if row["arm"] == "source" else str(row["completed_training_epochs"]) + "/" + (f'{row["training_seconds"]:.1f}' if row["training_seconds"] is not None else "pending"), row["status"]] for row in screen_rows])
    clauses += ["完整源表：" + screen_link + "；逐轮耗时：" + cost_link + "。", "", "## 三seed内部复核", "",
                "下表逐seed保留development与confirmation口径。三seed共享同一历史图像集，不是三个独立队列；均值和范围只描述训练随机性，不构成独立样本置信区间。", ""]
    clauses += md_table(["臂", "seed", "fold", "分类Acc", "主F1", "TP/FP/FN", "负FP/图", "状态"],
        [[row["arm"], row["seed"], row["fold"], row["classification_accuracy"], row["f1"],
          "/".join(str(row[key]) for key in ("tp", "fp", "fn")) if row["status"] == "evaluated" else None,
          row["negative_fp_per_image"], row["status"]] for row in confirmation_rows])
    def span(row, field):
        return f'{row[field + "_mean"]:.4f} [{row[field + "_min"]:.4f}, {row[field + "_max"]:.4f}]' if row["status"] == "complete" else None
    clauses += ["每seed源表：" + confirmation_link + "。三seed全部完成后才报告以下算术均值[min,max]；它不是把框或图复制三次后计算的独立样本统计。", ""]
    clauses += md_table(["臂", "fold", "已完成seed", "分类Acc均值[范围]", "F1均值[范围]", "负FP/图均值[范围]", "状态"],
        [[row["arm"], row["fold"], str(row["available_seeds"]) + "/3", span(row, "classification_accuracy"), span(row, "f1"), span(row, "negative_fp_per_image"), row["status"]] for row in aggregate_rows])
    clauses += ["均值、范围及TP/FP/FN完整源表：" + aggregate_link + "。", "", "### 相对baseline与highres的配对差值", "",
                "差值=该臂−同seed对照；正F1/TP表示数值增大，正FP/FN或负例FP/图表示错误增加。以下不添加事后合格门槛。", ""]
    clauses += md_table(["臂−对照", "seed", "fold", "Δ分类Acc", "ΔF1", "ΔTP/FP/FN", "Δ负FP/图", "状态"],
        [[row["arm"] + "−" + row["reference"], row["seed"], row["fold"], row["delta_classification_accuracy"], row["delta_f1"],
          "/".join(str(row["delta_" + key]) for key in ("tp", "fp", "fn")) if row["status"] == "evaluated" else None,
          row["delta_negative_fp_per_image"], row["status"]] for row in paired_rows])
    clauses += ["配对源表：" + paired_link + "。", "", "### clDice相对同伪标签BCE的专门对照", "",
                "只有cldice相对ridge_bce的差值能描述额外clDice项的增量。若stage2未保留两臂，其缺失对照明确为not_scheduled_in_locked_plan，不新增预算外训练，不仅凭优于highres归因于clDice。", ""]
    clauses += md_table(["stage", "seed", "fold", "ΔF1", "ΔTP/FP/FN", "Δ负FP/图", "状态"],
        [[row["stage"], row["seed"], row["fold"], row["delta_f1"],
          "/".join(str(row["delta_" + key]) for key in ("tp", "fp", "fn")) if row["status"] == "evaluated" else None,
          row["delta_negative_fp_per_image"], row["status"]] for row in cldice_rows])
    clauses += ["clDice专门对照源表：" + cldice_link + "。", "", "## 固定同权重机制诊断", "",
                "诊断对象是stage1首候选的seed2026 final12权重，主强度保持0.5。alpha0不会恢复独立baseline，因为该臂骨干等权重已微调；alpha0.75并非在该强度下训练所得。四强度全部展示，不选择最优alpha。", ""]
    clauses += md_table(["臂", "alpha", "分类Acc", "dev F1", "confirmation F1", "dev TP/FP/FN", "confirmation TP/FP/FN", "负FP/图", "状态"],
        [[row["arm"], row["alpha"], row["classification_accuracy"], row["development_f1"], row["confirmation_f1"],
          row["development_counts"], row["confirmation_counts"], row["negative_fp_per_image"], row["status"]] for row in mechanism_rows])
    clauses += ["机制源表：" + mechanism_link + "；四map、双gate、全部fold源表：" + all_maps_link + "。", "", "## 图、源表与质检状态", "",
                "所有正式图保留PNG/PDF/SVG、源CSV和输入SHA256；病例板同时绑定NPZ及数组SHA。程序布局检查和已有raw预检不替代最终32个彩色/灰度视图的实际复核及独立P2。", ""]
    for entry in figure_manifest["figures"]:
        clauses.append("- " + md_link(root / "figures" / (entry["stem"] + ".png"), entry["stem"]) + "；" + md_link(entry["source_csv"], "源CSV") + "；实际视觉质检=" + entry["actual_visual_review"])
    clauses += ["", "图清单：" + md_link(reports / "figure_manifest.json") + "；图表契约：" + md_link(reports / "figure_contracts.md") + "。", "",
                "## 结论边界", "", "本报告不自动选择新赢家，也不把建议稿中的三seed门槛当成执行结果。候选资格和fallback身份仅来自已锁selection.json；seed复核和机制曲线只提供约定范围内的描述。任何数值增益仍受历史样本已观察、固定划分同源风险、弱监督伪标签、参数/算力未完全匹配及小样本限制；阴性结果也只约束本轮具体适配、监督代理和预算。", "",
                "最终结论状态仍为`pending_actual_P2`；缺失结果不填充、不外推。", ""]
    report_path = reports / "空间形态方案对照报告.md"
    report_path.write_text("\n".join(clauses), encoding="utf-8")
    write_json(reports / "report_source_manifest.json", dict(status="pending_actual_P2", report=str(report_path), report_sha256=sha(report_path),
        source_code_sha256=sha(__file__), tables=[dict(path=str(path), sha256=sha(path)) for path in tables],
        input_sources=[dict(path=str(path.resolve()), sha256=sha(path)) for path in dict.fromkeys(input_sources)],
        selection_decisions="Read locked stage1 selection only; no report-time selection or three-seed threshold"))
    return report_path


def process_training(root, writer):
    paths = sorted((root / "results/training").glob("*/**/epoch_metrics.csv"))
    groups = {}
    for path in paths:
        records = read_csv(path)
        if not records:
            continue
        first = records[0]
        if first.get("stage") != "screen" or int(first["seed"]) != 2026:
            continue
        arm = first["arm"]
        if arm not in ARMS or arm in groups:
            raise RuntimeError("Duplicate/unknown screen training curve")
        if {int(row["epoch"]) for row in records if int(row["epoch"]) > 0} != set(range(1, 13)):
            continue
        groups[arm] = (path, records)
    if set(groups) != set(ARMS):
        for stem in ("process_q1_validation_trajectory", "process_q1_training_ce"):
            writer.defer(stem, "Complete12-epoch seed2026 screen curves unavailable for: " + ", ".join(sorted(set(ARMS) - set(groups))))
        return
    all_rows = [row for arm in ARMS for row in groups[arm][1]]
    sources = [groups[arm][0] for arm in ARMS]
    for field, stem, ylabel, claim in (
        ("val_accuracy", "process_q1_validation_trajectory", "Classification validation accuracy", "All screen arms follow the same fixed12-epoch schedule."),
        ("train_ce", "process_q1_training_ce", "Training classification cross-entropy", "The observed classification optimization paths remain visible for every screen arm.")):
        fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, sharey=True)
        for index, ax in enumerate(axes):
            for position, arm in enumerate(ARMS[index * 4:(index + 1) * 4]):
                records = sorted(groups[arm][1], key=lambda row: int(row["epoch"]))
                records = [row for row in records if row.get(field) not in (None, "")]
                ax.plot([int(row["epoch"]) for row in records], [numeric(row[field]) for row in records],
                        color=COLORS[arm], marker=("o", "s", "^", "D")[position], markersize=2.5,
                        lw=1.05, linestyle=("-", "--", "-.", ":")[position], label=LABELS[arm])
            ax.set_ylabel(ylabel); ax.legend(frameon=False, ncol=2, loc="best")
            ax.set_xlim(0, 12); ax.set_ylim(bottom=0)
            if field == "val_accuracy":
                ax.set_ylim(0, 1)
        axes[-1].set_xlabel("Epoch (seed2026; fixed final checkpoint at12)")
        panel_labels(axes)
        writer.save(fig, stem, "process", claim, all_rows, sources,
                    "Two aligned line panels with four arms each; epochs are ordered observations.",
                    "One screen seed; no error bars. Auxiliary losses differ in semantics and are not pooled with classification CE.")


def prepare_results(root, writer):
    screen_path, confirmation_path = root / "results/screen_summary.json", root / "results/confirmation_summary.json"
    if not screen_path.exists():
        for stem in ("result_q1_development_screen", "result_q1_internal_confirmation", "result_q1_four_maps"):
            writer.defer(stem, "Completed screen summary unavailable")
        return [], []
    screen = result_list(screen_path)
    for result in screen:
        validate_result(result)
    screened = [result for result in screen if arm_key(result) in ARMS and int(result["seed"]) == 2026]
    screened_arms = [arm_key(result) for result in screened]
    if len(screened_arms) != len(set(screened_arms)):
        raise RuntimeError("Duplicate screen evaluation")
    if set(screened_arms) != set(ARMS):
        for stem in ("result_q1_development_screen", "result_q1_internal_confirmation", "result_q1_four_maps"):
            writer.defer(stem, "Screen evaluation incomplete for: " + ", ".join(sorted(set(ARMS) - set(screened_arms))))
        return screen, []
    lookup = {arm_key(result): result for result in screen}
    order = (["source"] if "source" in lookup else []) + list(ARMS)
    values = [lookup[arm] for arm in order]
    records = flatten_results(values)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.8), sharey=True)
    for index, arm in enumerate(order):
        result = lookup[arm]
        color = COLORS.get(arm, "#777777")
        axes[0].scatter(metric(result)["f1"], index, color=color, marker="s" if arm == "source" else "o", s=28)
        axes[1].scatter(metric(result, negative=True)["fp_per_image"], index, color=color, marker="s" if arm == "source" else "o", s=28)
    axes[0].set_yticks(range(len(order)), [LABELS[arm] for arm in order]); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1); axes[0].set_xlabel("Development pooled box F1 (27 images /32 boxes)")
    axes[1].set_xlim(left=0); axes[1].set_xlabel("Candidates per negative image (n=40)")
    panel_labels(axes)
    writer.save(fig, "result_q1_development_screen", "result", "The development screen retains every adaptation and the fixed reference arms.",
                records, result_sources(values, [screen_path]), "Aligned dot plots of primary development F1 and separate negative guardrail.",
                PRIMARY + " Highres qualification uses baseline; other adaptations use baseline and highres. Negative candidates are separate from45-box F1. " + HISTORY)
    if not confirmation_path.exists():
        for stem in ("result_q1_internal_confirmation", "result_q1_four_maps"):
            writer.defer(stem, "Completed confirmation summary unavailable")
        return screen, []
    confirmation = result_list(confirmation_path)
    for result in confirmation:
        validate_result(result)
    eligible = [result for result in confirmation if arm_key(result) != "source"]
    arms = sorted({arm_key(result) for result in eligible}, key=lambda arm: ARMS.index(arm))
    if not {"baseline", "highres"}.issubset(arms):
        for stem in ("result_q1_internal_confirmation", "result_q1_four_maps"):
            writer.defer(stem, "Confirmation controls not complete")
        return screen, confirmation
    for arm in arms:
        seeds = [int(row["seed"]) for row in eligible if arm_key(row) == arm]
        if len(seeds) != len(set(seeds)) or set(seeds) - {2026, 26, 42}:
            raise RuntimeError("Duplicate/unregistered confirmation seed")
        if set(seeds) != {2026, 26, 42}:
            for stem in ("result_q1_internal_confirmation", "result_q1_four_maps"):
                writer.defer(stem, "Confirmation seeds incomplete for: " + arm)
            return screen, confirmation
    selection = read_json(root / "results/selection.json")
    selected_top(root)  # Verify the locked stage1 diagnostic identity; do not re-rank here.
    expected_arms = set(["baseline", "highres", *selection["candidate_arms"]])
    if set(arms) - expected_arms:
        raise RuntimeError("Unregistered confirmation arm")
    if set(arms) != expected_arms:
        for stem in ("result_q1_internal_confirmation", "result_q1_four_maps"):
            writer.defer(stem, "Locked confirmation arm coverage incomplete")
        return screen, confirmation
    sources = result_sources(confirmation, [screen_path, confirmation_path, root / "results/selection.json"])
    records = flatten_results(confirmation)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    seed_style = {2026: ("o", -.16), 26: ("s", 0), 42: ("^", .16)}
    for result in eligible:
        arm, seed = arm_key(result), int(result["seed"])
        marker, offset = seed_style[seed]
        x = arms.index(arm) + offset
        axes[0].scatter(x, metric(result, "confirmation")["f1"], color=COLORS[arm], marker=marker, s=28)
        axes[1].scatter(x, result["classification"]["accuracy"], color=COLORS[arm], marker=marker, s=28)
    for ax in axes:
        ax.set_xticks(range(len(arms)), [LABELS[arm] for arm in arms], rotation=20, ha="right")
        ax.set_ylim(0, 1); ax.set_xlim(-.5, len(arms) - .5)
    axes[0].set_ylabel("Confirmation pooled box F1 (12 images /13 boxes)")
    axes[1].set_ylabel("Classification accuracy (1095 images)")
    handles = [plt.Line2D([], [], color="#444444", marker=seed_style[seed][0], linestyle="", label="Seed " + str(seed)) for seed in (2026, 26, 42)]
    axes[1].legend(handles=handles, frameon=False, loc="lower right")
    panel_labels(axes)
    writer.save(fig, "result_q1_internal_confirmation", "result", "The locked candidates and both controls are shown for every preregistered seed.",
                records, sources, "Individual seed dots; no inferred sampling interval or pooled seed bar.",
                PRIMARY + " Descriptive stability review only; no three-seed selection threshold or candidate reselection. Seeds share the same observed image set. " + HISTORY)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), sharey=True)
    for ax, map_name, label in zip(axes.ravel(), MAPS, MAP_LABELS):
        for result in eligible:
            arm, seed = arm_key(result), int(result["seed"])
            marker, offset = seed_style[seed]
            ax.scatter(arms.index(arm) + offset, metric(result, "confirmation", map_name)["f1"],
                       color=COLORS[arm], marker=marker, s=25)
        ax.set_xticks(range(len(arms)), [LABELS[arm] for arm in arms], rotation=20, ha="right")
        ax.set_ylim(0, 1); ax.set_xlim(-.5, len(arms) - .5)
        ax.set_ylabel("Confirmation box F1"); ax.text(.97, .94, label, transform=ax.transAxes, ha="right", va="top", fontsize=9)
    axes[0, 0].legend(handles=handles, frameon=False, loc="lower right", fontsize=6)
    panel_labels(axes)
    writer.save(fig, "result_q1_four_maps", "result", "The four frozen response definitions are retained instead of selecting a favorable map.",
                records, sources, "Four response-specific dot panels with individual training seed markers.",
                "All panels use fixed class1 and no classification gate; M3 is the preregistered primary. " + HISTORY)
    return screen, confirmation


def prepare_mechanism(root, writer):
    path = root / "results/mechanism_summary.json"
    if not path.exists():
        writer.defer("process_q1_fixed_strength", "Fixed same-weight alpha diagnosis not complete")
        return
    results = result_list(path)
    diagnostic_arm = selected_top(root)
    records, grouped = [], {}
    for result in results:
        validate_result(result)
        identity = read_json(result["paths"]["identity"])
        alpha = identity.get("strength_override")
        if alpha is None:
            raise RuntimeError("Mechanism result lacks explicit strength override")
        arm = arm_key(result)
        if arm != diagnostic_arm or int(result["seed"]) != 2026:
            raise RuntimeError("Mechanism diagnostic must use the first stage1-locked candidate at seed2026")
        records.append(dict(arm=arm, seed=result["seed"], alpha=float(alpha), checkpoint_sha256=result["checkpoint_sha256"],
            development_f1=metric(result, "development")["f1"], confirmation_f1=metric(result, "confirmation")["f1"],
            negative_fp_per_image=metric(result, negative=True)["fp_per_image"], classification_accuracy=result["classification"]["accuracy"]))
        grouped.setdefault((arm, int(result["seed"])), []).append(records[-1])
    for key, group in grouped.items():
        strengths = [row["alpha"] for row in group]
        if len(strengths) != len(set(strengths)) or set(strengths) - {0, .25, .5, .75} or len({row["checkpoint_sha256"] for row in group}) != 1:
            raise RuntimeError("Mechanism diagnosis changed weights or contains duplicate/unregistered alpha")
        if set(strengths) != {0, .25, .5, .75}:
            writer.defer("process_q1_fixed_strength", "Four fixed alpha evaluations incomplete")
            return
    if not records:
        writer.defer("process_q1_fixed_strength", "Four fixed alpha evaluations unavailable")
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for index, ((arm, seed), group) in enumerate(sorted(grouped.items())):
        ordered = sorted(group, key=lambda row: row["alpha"])
        style = ("o", "s", "^", "D")[index % 4]
        for ax, field in zip(axes, ("confirmation_f1", "negative_fp_per_image")):
            ax.plot([row["alpha"] for row in ordered], [row[field] for row in ordered], marker=style, markersize=3,
                    color=COLORS[arm], linestyle=("-", "--", ":")[index % 3], label=LABELS[arm] + " / " + str(seed))
            ax.set_xticks([0, .25, .5, .75]); ax.set_xlabel("Fixed branch strength alpha (same weights)")
    axes[0].set_ylabel("Confirmation pooled box F1"); axes[0].set_ylim(0, 1)
    axes[1].set_ylabel("Candidates per negative image"); axes[1].set_ylim(bottom=0)
    axes[1].legend(frameon=False, loc="best")
    panel_labels(axes)
    writer.save(fig, "process_q1_fixed_strength", "process", "The branch-strength response is a fixed same-weight diagnostic, not an alpha search.",
                records, result_sources(results, [path, root / "results/selection.json"]), "Two fixed-alpha response curves; all four preregistered strengths shown.",
                "Object fixed as the first stage1 candidate at seed2026; no three-seed reselection, retraining or best-alpha selection. Alpha0 does not make highres/reference backbones identical. " + HISTORY)


def load_case(result, identifier, expected):
    directory = Path(result["paths"]["localization_cache"])
    meta_path, npz_path = directory / (identifier + ".json"), directory / (identifier + ".npz")
    if not meta_path.exists() or not npz_path.exists():
        return None
    meta = read_json(meta_path)
    if sha(npz_path) != meta["npz_sha256"] or meta["checkpoint_sha256"] != result["checkpoint_sha256"] or meta["input_sha256"] != sha(expected["path"]):
        raise RuntimeError("Case cache provenance mismatch")
    with np.load(npz_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    if {key: array_sha(value) for key, value in arrays.items()} != meta["array_sha256"]:
        raise RuntimeError("Case array SHA256 mismatch")
    feature = arrays["normalized__" + MAPS[-1]]
    if feature.shape != (440, 440) or not np.isfinite(feature).all() or feature.min() < 0 or feature.max() > 1:
        raise RuntimeError("Case normalized feature invalid")
    detail_path = directory.parent / "boxes_and_matches.json"
    detail = [row for row in read_json(detail_path) if row["id"] == identifier and row["map"] == MAPS[-1]]
    if len(detail) != 1:
        raise RuntimeError("Case detailed prediction coverage changed")
    return meta, arrays, detail[0], [meta_path, npz_path, detail_path]


def selected_top(root):
    selection = read_json(root / "results/selection.json")
    candidates = selection.get("candidate_arms")
    if (selection.get("locked") is not True or selection.get("selection_scope") != "development"
            or not isinstance(candidates, list) or not 1 <= len(candidates) <= 2
            or len(set(candidates)) != len(candidates)
            or any(arm not in ARMS or arm == "baseline" for arm in candidates)
            or selection.get("diagnostic_arm") != candidates[0]):
        raise RuntimeError("Expected stage1 development-locked candidates and diagnostic_arm equal to the first candidate")
    return candidates[0]


def prepare_cases(root, writer, screen, confirmation):
    cases_path, selection_path = root / "results/evaluation/preregistered_cases.json", root / "results/selection.json"
    if not screen or not confirmation or not cases_path.exists() or not selection_path.exists():
        writer.defer("case_q1_01_to_06", "Six source/baseline/highres/selected seed2026 case caches unavailable")
        return
    top = selected_top(root)
    if top not in ARMS or top == "baseline":
        raise RuntimeError("Invalid selected top adaptation")
    all_results = screen + confirmation
    targets = {}
    for arm in dict.fromkeys(("source", "baseline", "highres", top)):
        matches = [row for row in all_results if arm_key(row) == arm and int(row["seed"]) == 2026]
        # Prefer the confirmation-stage evaluation of the identical screen weights.
        matches.sort(key=lambda row: row["stage"] == "confirmation", reverse=True)
        if not matches:
            writer.defer("case_q1_01_to_06", "Missing case comparison arm " + arm)
            return
        targets[arm] = matches
    specification = read_json(cases_path)
    records = specification["records"]
    identifiers = specification["selected_ids"]
    if len(records) != 6 or len(identifiers) != 6 or len(set(identifiers)) != 6:
        raise RuntimeError("Exactly six frozen case records required")
    for index, (identifier, record) in enumerate(zip(identifiers, records), 1):
        loaded = {}
        for arm, candidates in targets.items():
            for result in candidates:
                value = load_case(result, identifier, record)
                if value is not None:
                    loaded[arm] = (result, value)
                    break
        stem = f"case_q1_{index:02d}"
        if len(loaded) != len(targets):
            writer.defer(stem, "Missing selected-case caches for " + ", ".join(sorted(set(targets) - set(loaded))))
            continue
        arms = list(targets)
        fig, axes = plt.subplots(1, len(arms) + 1, figsize=(7.2, 2.05), gridspec_kw=dict(wspace=.035))
        with Image.open(record["path"]) as image:
            pixels = np.asarray(image.convert("L").resize((440, 440), Image.Resampling.BILINEAR))
        axes[0].imshow(pixels, cmap="gray", vmin=0, vmax=255); axes[0].set_title("Input + accepted GT", fontsize=8)
        source_rows, sources = [], [cases_path, selection_path, Path(record["path"])]
        for box in next(iter(loaded.values()))[1][0]["gt_boxes"]:
            x0, y0, x1, y1 = box
            axes[0].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, color="white", lw=.9, linestyle="--"))
        for ax, arm in zip(axes[1:], arms):
            result, (meta, arrays, detail, bound_paths) = loaded[arm]
            feature = arrays["normalized__" + MAPS[-1]]
            ax.imshow(pixels, cmap="gray", vmin=0, vmax=255)
            response_artist = ax.imshow(feature, cmap="magma", vmin=0, vmax=1, alpha=.7)
            for box in meta["gt_boxes"]:
                x0, y0, x1, y1 = box
                ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, color="white", lw=.8, linestyle="--"))
            # Predictions come directly from the frozen threshold/matcher output.
            predictions = detail["predictions"]
            for prediction in predictions:
                box = prediction.get("box", prediction.get("bbox")) if isinstance(prediction, dict) else prediction
                if box is None:
                    raise RuntimeError("Prediction box schema unknown; no guessed rectangles")
                x0, y0, x1, y1 = box
                ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, color="#00FFFF", lw=.7))
            ax.set_title(LABELS[arm], fontsize=8)
            source_rows.append(dict(case_number=index, id=identifier, filename=record["filename"], fold=meta["fold"],
                arm=arm, seed=2026, checkpoint_sha256=result["checkpoint_sha256"], native_size=meta["native_size"],
                normalized_map="normalized__" + MAPS[-1], npz_path=str(bound_paths[1]), npz_sha256=sha(bound_paths[1]),
                gt_boxes=meta["gt_boxes"], predictions=predictions, matches=detail["matches"],
                pred_cls=meta["pred_cls"], vortex_probability=meta["vortex_probability"]))
            sources += bound_paths + [Path(result["paths"]["identity"])]
        for ax in axes:
            ax.set_axis_off(); ax.set_xlim(0, 440); ax.set_ylim(440, 0)
        # A common scalar scale and the rectangle legend travel with each plate.
        fig.colorbar(response_artist, ax=list(axes), fraction=.017, pad=.012, ticks=[0, .5, 1])
        fig.supxlabel("M3 response [0,1]; white dashed: accepted GT; cyan: threshold components", fontsize=7)
        writer.save(fig, stem, "case", "A filename-order preregistered case shows the same fixed primary map across comparison arms.",
                    source_rows, sources, str(len(axes)) + " image panels at a common440x440 scale; white dashed GT and cyan prediction rectangles.",
                    "Response is per-image/map min-max normalized; colors are not calibrated confidence. Seed2026 only; no case selection from results. " + HISTORY, dpi=300)


def prepare_flow(root, writer):
    config_path = root / "config.json"
    config = read_json(config_path)
    if tuple(config["arms"]) != ARMS or int(config["epochs"]) != 12 or int(config["maximum_arm_epochs"]) != 192:
        raise RuntimeError("Flow protocol differs from frozen experiment")
    nodes = [
        ("inputs", "Original split + historical GT\n4380 train /1095 val;39 images /45 boxes", .5, .91, "input"),
        ("adapt", "Same source start;8 weakly supervised arms\n12 epochs, seed2026", .5, .73, "process"),
        ("screen", "Development only:27 images /32 boxes\nM3 F1 + TP + shared negative guardrail", .5, .55, "process"),
        ("lock", "Stage1: lock up to2 candidates (or1 fallback)\nfirst candidate = diagnostic object; retain controls", .5, .37, "process"),
        ("review", "Internal confirmation:12 images /13 boxes\n3 seeds: stability review, no reselection\nbudget <=192 arm-epochs", .29, .18, "process"),
        ("alpha", "First locked candidate, seed2026\nsame-weight alpha:0,0.25,0.5,0.75\nno alpha or object reselection", .76, .18, "process"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 5.1)); ax.set_axis_off(); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    for name, label, x, y, kind in nodes:
        width, height = (.83, .11) if y > .2 else (.43, .12)
        patch = FancyBboxPatch((x-width/2, y-height/2), width, height, boxstyle="round,pad=0.012" if kind == "input" else "square,pad=0.008",
                               facecolor="#F0F0F0", edgecolor="#555555", lw=.9)
        ax.add_patch(patch); ax.text(x, y, label, ha="center", va="center", fontsize=8)
    for start, end in (((.5, .85), (.5, .80)), ((.5, .67), (.5, .62)), ((.5, .49), (.5, .44)),
                       ((.5, .30), (.29, .25)), ((.5, .30), (.76, .25))):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, color="#555555", lw=.9))
    ax.text(.5, .045, "Outputs: completed metrics, frozen caches, nine data figures and six preregistered case plates", ha="center", va="center", fontsize=8)
    flow_rows = [dict(node=name, label=label, x=x, y=y, kind=kind) for name, label, x, y, kind in nodes]
    writer.save(fig, "flow_overall_model", "flow", "The fixed workflow separates development selection from bounded internal confirmation.",
                flow_rows, [config_path], "Code/protocol-derived workflow; method figure excluded from raw/process/result quotas.",
                "Incremental adaptations; neither original-algorithm reproductions nor independent external validation. " + HISTORY)


def finish(root, writer, raw_only):
    counts = Counter(row["category"] for row in writer.entries)
    expected = dict(raw=3, process=3, result=3, flow=1, case=6)
    complete = not writer.pending and all(counts.get(key, 0) >= value for key, value in expected.items())
    manifest = dict(status="complete_pending_actual_visual_review" if complete else "pending", raw_only=raw_only,
        generated_utc=datetime.now(timezone.utc).isoformat(), question="q1", expected_logical_figures=expected,
        generated_logical_figures=dict(counts), figures=writer.entries, pending=writer.pending,
        actual_visual_review="pending", required_visual_review_items=list(QA_ITEMS),
        source_code=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__)),
        history_warning=HISTORY, executed_selection_contract=SELECTION_NOTE,
        limitations=["Original split retained with known overlap risk", "All39 localization images previously observed",
            "40 negatives have AI image-level labels, not expert spatial annotations", "Three seeds share the same cohort; no independent-cohort CI"])
    write_json(root / "reports/figure_manifest.json", manifest)
    write_json(root / "reports/data_profile.json", writer.eda)
    write_json(root / "reports/figure_contracts.json", writer.contracts)
    lines = ["# 图表契约", "", "q1：空间形态比较与内部复核。", "", HISTORY, "", SELECTION_NOTE, "",
             "正式数据图600dpi；病例板300dpi。均保留TrueType PDF、可编辑SVG及150dpi彩色/灰度预览。", "",
             "程序布局检查不等于实际视觉质检；图表清单在实际逐图打开前保留pending。", ""]
    for contract in writer.contracts:
        lines += ["## " + contract["stem"], "", "- 核心论点：" + contract["core_claim"],
                  "- 证据：" + contract["evidence_chain"], "- 统计口径：" + contract["statistical_unit"],
                  "- 不确定性：" + contract["uncertainty"], "- 限制：" + contract["caveat"],
                  "- 源表：" + contract["source_csv"], ""]
    (root / "reports/figure_contracts.md").write_text("\n".join(lines), encoding="utf-8")
    report_path = write_comparison_report(root, manifest)
    manifest["comparison_report"] = dict(path=str(report_path), sha256=sha(report_path), status="pending_actual_P2")
    write_json(root / "reports/figure_manifest.json", manifest)
    # QA records are independently written and hash-bound. Never overwrite them
    # or promote previous reviews to the current rendering automatically.
    return manifest


def report(root=ROOT, raw_only=False):
    root = Path(root).resolve()
    if root != ROOT:
        raise ValueError("Report is confined to its independent experiment root")
    setup_style()
    writer = FigureWriter(root)
    required = [root / "config.json", root / "results/input_manifest.csv"]
    absent = [str(path) for path in required if not path.exists()]
    if absent:
        writer.defer("raw_figures", "Missing inputs: " + ", ".join(absent))
        return finish(root, writer, raw_only)
    prepare_raw(root, writer)
    prepare_flow(root, writer)
    if not raw_only:
        process_training(root, writer)
        screen, confirmation = prepare_results(root, writer)
        prepare_mechanism(root, writer)
        prepare_cases(root, writer, screen, confirmation)
    else:
        writer.defer("formal_outputs", "Raw-only preflight; training/evaluation figures intentionally pending")
    return finish(root, writer, raw_only)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--raw-only", action="store_true")
    args = parser.parse_args()
    value = report(args.root, args.raw_only)
    print(json.dumps(dict(status=value["status"], counts=value["generated_logical_figures"], pending=value["pending"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
