"""Rebuild the supplementary report from real, completed or partial artifacts.

No training, inference, data modification, threshold selection, or package
installation occurs here. Reported groups retain checkpoint and class-strategy
provenance. The original train/validation split is deliberately preserved.

Public API: generate_report(results_root, output_dir, protocol=None)
CLI: python report_results.py --results-root ROOT --output-dir REPORT
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path

DEFAULT_ROOT = Path(r"D:\CodexExperiments\classification\20261014_tasks1245")
DEFAULT_SKILL = Path(r"C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure")
VARIANTS = ("spatial_only", "channel_only", "spatial_channel", "parallel_spatial_channel")
VARIANT_LABEL = {"spatial_only": "Spatial only", "channel_only": "Channel only",
                 "spatial_channel": "Serial S + C", "parallel_spatial_channel": "Parallel S + C"}
MAPS = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
MAP_LABEL = dict(zip(MAPS, ("SAF", "SA x SAF", "PSA", "PSA x SAF")))
COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7")
MARKERS = ("o", "s", "^", "D")
LINES = ("-", "--", "-.", ":")
SOURCE_NAMES = {
    "epoch_metrics.csv": "training_history",
    "aggregate_metrics.csv": "training_aggregate_raw",
    "summary_metrics.csv": "localization",
    "classification_summary.csv": "robust_classification",
    "localization_summary.csv": "robust_localization",
    "paired_classification_summary.csv": "paired_classification",
    "paired_localization_summary.csv": "paired_localization",
    "threshold_grid.csv": "threshold_grid",
    "complexity_summary.csv": "complexity",
    "latency_samples.csv": "latency_samples",
    "reviewed_difficulty_group_metrics.csv": "difficulty",
}


def _safe(value):
    if isinstance(value, dict):
        return {str(k): _safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return _safe(value.tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def _load_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return default


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv(path, rows):
    """An absent result never produces a header-only placeholder table."""
    rows = list(rows)
    if not rows:
        return None
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})
    os.replace(tmp, path)
    return path


def _number(value):
    if value is None or str(value).strip() in {"", "None", "nan", "NaN", "null"}:
        return None
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (TypeError, ValueError):
        return None


def _under(path, root):
    return path == root or root in path.parents


def _provenance(directory, root):
    """Nearest configuration wins; never collapse different class strategies."""
    config = {}
    current = directory
    while _under(current, root):
        for name in ("config.json", "perturbation_protocol.json", "protocol.json", "resolved_config.json"):
            data = _load_json(current / name, {})
            if isinstance(data, dict):
                for key, value in data.items():
                    config.setdefault(key, value)
        if current == root:
            break
        current = current.parent
    # Threshold scans store the cache reference instead of repeating a model
    # identity. Follow only that local JSON metadata, without loading a model.
    cache_path = config.get("cache_dir")
    if cache_path:
        cache_config = _load_json(Path(cache_path).parent / "config.json", {})
        if isinstance(cache_config, dict):
            for key, value in cache_config.items():
                config.setdefault(key, value)
    checkpoint = config.get("checkpoint", {})
    if isinstance(checkpoint, str):
        checkpoint = {"checkpoint": checkpoint}
    if not isinstance(checkpoint, dict):
        checkpoint = {}
    path = checkpoint.get("checkpoint", "")
    variant = checkpoint.get("checkpoint_variant", config.get("variant"))
    if path and _under(Path(path).resolve(), root / "training"):
        cohort = "new_training"
    elif variant in VARIANTS:
        cohort = "new_training"
    elif checkpoint:
        cohort = "legacy_checkpoint"
    else:
        cohort = "unresolved_provenance"
    if "fixed" in str(config.get("class_strategy", "")):
        strategy = "fixed"
    else:
        strategy = str(config.get("class_strategy", "not_applicable"))
    return {"result_directory": str(directory), "cohort": cohort,
            "class_strategy": strategy, "checkpoint_path": path,
            "checkpoint_id": checkpoint.get("checkpoint_sha256", path or "unknown"),
            "checkpoint_variant": variant, "target_class": config.get("target_class"),
            "image_size": config.get("image_size", config.get("input_shape")),
            "input_signature": json.dumps(config.get("input_shape", config.get("image_size"))),
            "condition_config": config.get("condition"), "experiment": config.get("experiment", ""),
            "scope_descriptions": config.get("scope_descriptions", {}),
            "flop_convention": config.get("flop_convention", {}),
            "completion": _load_json(directory / "completion.json", {})}


def _localization_three_seed_summary(rows):
    """Aggregate only comparable new serial clean fixed-vortex checkpoints.

    The same 39 images/45 boxes are evaluated repeatedly; n=3 is model seeds,
    never 117 independent images. Keep every original row in the primary table.
    """
    seeds = (26, 42, 2026)
    selected, excluded = defaultdict(list), defaultdict(int)
    for row in rows:
        rules = (
            (row.get("cohort") == "new_training", "legacy or unresolved checkpoint"),
            (row.get("checkpoint_variant") == "spatial_channel", "different architecture"),
            (row.get("class_strategy") == "fixed", "different class strategy"),
            (_number(row.get("target_class")) == 1, "different target class"),
            (row.get("condition_config") == "clean", "different or unresolved condition"),
            (_number(row.get("image_count")) == 39 and _number(row.get("gt_count")) == 45,
             "negative diagnostic or different evaluation set"),
            (_number(row.get("heatmap_threshold")) == .2 and _number(row.get("iou_threshold")) == .5,
             "different operating thresholds"),
            (row.get("map") in MAPS, "different map"),
        )
        rejected = next((reason for accepted, reason in rules if not accepted), None)
        if rejected:
            excluded[rejected] += 1
            continue
        path = row.get("checkpoint_path")
        seed_parts = {int(part[5:]) for part in Path(path).parts
                      if part.startswith("seed_") and part[5:].isdigit()} if isinstance(path, str) else set()
        if len(seed_parts) != 1 or next(iter(seed_parts)) not in seeds:
            excluded["missing, ambiguous, or unplanned seed in actual checkpoint path"] += 1
            continue
        selected[(next(iter(seed_parts)), row["map"])].append(row)
    audit = {"input_localization_rows": len(rows), "eligible_rows": sum(map(len, selected.values())),
             "excluded_from_aggregate_only": dict(excluded), "raw_table_rows_removed": 0,
             "selection": "new spatial_channel; clean; fixed target class1;39 images45 boxes;heatmap>=0.2;IoU>0.5;ungated",
             "statistic": "unweighted mean and sample SD(ddof=1) over seeds26,42,2026; pooled P/R/F1 inside each seed",
             "n_unit": "trained model seeds, sharing the same image/GT manifest"}
    invalid = [(seed, name, len(selected[(seed, name)])) for seed in seeds for name in MAPS
               if len(selected[(seed, name)]) != 1]
    if invalid:
        audit.update(status="incomplete", missing_or_duplicate_seed_map_groups=invalid)
        return [], audit
    manifest_hashes = {}
    for seed in seeds:
        row = selected[(seed, MAPS[0])][0]
        manifest = _load_json(Path(row["result_directory"]) / "config.json", {}).get("input_manifest")
        if not manifest or len(manifest) != 39:
            audit.update(status="incomplete", reason=f"Missing39-image input manifest for seed{seed}")
            return [], audit
        manifest_hashes[str(seed)] = hashlib.sha256(json.dumps(manifest, sort_keys=True,
                                            ensure_ascii=False).encode("utf-8")).hexdigest()
    if len(set(manifest_hashes.values())) != 1:
        audit.update(status="incomplete", reason="The three image/GT manifests differ", manifest_sha256=manifest_hashes)
        return [], audit
    summaries = []
    for name in MAPS:
        group = [selected[(seed, name)][0] for seed in seeds]
        record = {"map": name, "variant": "spatial_channel", "cohort": "new_training",
                  "class_strategy": "fixed", "target_class": 1, "condition": "clean",
                  "n_seeds": 3, "seeds": ";".join(map(str, seeds)), "image_count_per_seed": 39,
                  "gt_count_per_seed": 45, "heatmap_threshold": .2, "iou_threshold": .5,
                  "iou_comparison": ">", "classifier_gate": "ungated primary map metrics",
                  "image_manifest_sha256": manifest_hashes[str(seeds[0])],
                  "source_files": [row["source_file"] for row in group],
                  "checkpoint_ids": [row["checkpoint_id"] for row in group]}
        for metric in ("precision", "recall", "f1"):
            values = [_number(row.get(metric)) for row in group]
            if any(value is None or not 0 <= value <= 1 for value in values):
                audit.update(status="incomplete", reason=f"Invalid actual{metric} values for{name}")
                return [], audit
            record[metric + "_mean"] = statistics.mean(values)
            record[metric + "_std"] = statistics.stdev(values)
        summaries.append(record)
    audit.update(status="complete", n_seeds=3, map_count=4, manifest_sha256=manifest_hashes,
                 included_source_files=sorted({row["source_file"] for group in selected.values() for row in group}))
    return summaries, audit


def collect_results(results_root, output_dir):
    """Read known result formats; keep exact source tables and read errors."""
    root, output = Path(results_root).resolve(), Path(output_dir).resolve()
    tables, sources, errors, context = defaultdict(list), [], [], {}
    if not root.exists():
        return tables, sources, [{"path": str(root), "error": "Results directory does not exist yet"}], context
    for path in sorted(root.rglob("*.csv")):
        if _under(path, output) or path.name not in SOURCE_NAMES:
            continue
        # Robustness already has one combined localization CSV. Its condition
        # child summaries are the same observations, not additional evidence.
        if path.name == "summary_metrics.csv" and any((p / "localization_summary.csv").exists()
                for p in path.parents if _under(p, root)):
            continue
        table_name = SOURCE_NAMES[path.name]
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            identity = _provenance(path.parent, root)
            context[str(path.parent)] = identity
            if table_name == "training_history":
                config = _load_json(path.parent / "resolved_config.json", {})
                identity.update(cohort="new_training", class_strategy="not_applicable",
                                variant=config.get("variant", path.parent.parent.name),
                                seed=config.get("seed", int(path.parent.name.split("_")[-1])),
                                total_epochs=config.get("epochs"))
            elif table_name == "training_aggregate_raw":
                identity.update(cohort="new_training", class_strategy="not_applicable")
            for row in rows:
                if table_name == "difficulty":
                    row = dict(row)
                    metrics = json.loads(row.pop("metrics", "{}"))
                    row.update(metrics)
                tables[table_name].append({**row, **{k: v for k, v in identity.items()
                                                    if k not in {"completion", "scope_descriptions", "flop_convention"}},
                                          "source_file": str(path)})
            sources.append({"path": str(path), "sha256": _sha(path), "table": table_name,
                            "row_count": len(rows), "empty_result": not rows})
        except (ValueError, OSError, KeyError) as error:
            errors.append({"path": str(path), "error": str(error)})
    for directory in sorted((root / "training").glob("*/seed_*")):
        config = _load_json(directory / "resolved_config.json", {})
        status = _load_json(directory / "run_status.json", {})
        variant = config.get("variant", directory.parent.name)
        seed = config.get("seed", int(directory.name.split("_")[-1]))
        tables["training_progress"].append({"variant": variant, "seed": seed,
            "status": status.get("status", "not_started"), "completed_epoch": status.get("completed_epoch", 0),
            "total_epochs": status.get("total_epochs", config.get("epochs")),
            "error": status.get("error"), "result_directory": str(directory)})
        for kind in ("best", "final"):
            path = directory / f"{kind}_metrics.json"
            result = _load_json(path, None)
            if result:
                checkpoint_path = directory / f"{kind}.pt"
                rejection = []
                if status.get("status") != "completed":
                    rejection.append("run_status is not completed")
                if status.get("completed_epoch") != config.get("epochs"):
                    rejection.append("terminal epoch does not match resolved config")
                if result.get("strict_reload") is not True:
                    rejection.append("formal strict reload is not confirmed")
                if not checkpoint_path.exists():
                    rejection.append("formal checkpoint file is absent")
                elif result.get("checkpoint_sha256") != _sha(checkpoint_path):
                    rejection.append("formal checkpoint hash mismatch")
                name = "training_unverified_outcomes" if rejection else "training_outcomes"
                tables[name].append({**result, "variant": variant, "seed": seed,
                    "checkpoint_kind": kind, "cohort": "new_training", "class_strategy": "not_applicable",
                    "run_status": status.get("status", "unknown"), "source_file": str(path),
                    "result_directory": str(directory), "verification_rejection": "; ".join(rejection)})
                sources.append({"path": str(path), "sha256": _sha(path), "table": name, "row_count": 1,
                                "verification_rejection": rejection})
    # Report aggregates are recomputed from verified runs. Keep upstream raw
    # aggregates separately so a stale/failed-run summary cannot contaminate SD.
    verified = defaultdict(list)
    for row in tables.get("training_outcomes", []):
        verified[(row["variant"], row["checkpoint_kind"])].append(row)
    for (variant, kind), rows in verified.items():
        summary = {"variant": variant, "checkpoint_kind": kind, "n_seeds": len(rows),
                   "seeds": ";".join(str(r["seed"]) for r in sorted(rows, key=lambda r: int(r["seed"]))),
                   "cohort": "new_training", "class_strategy": "not_applicable",
                   "source_files": [r["source_file"] for r in rows]}
        for metric in ("accuracy", "precision", "recall", "f1", "macro_f1", "balanced_accuracy", "roc_auc", "loss"):
            values = [_number(r.get(metric)) for r in rows]
            values = [v for v in values if v is not None]
            if values:
                summary[f"{metric}_mean"] = statistics.mean(values)
                summary[f"{metric}_std"] = statistics.stdev(values) if len(values) > 1 else None
        tables["training_aggregate"].append(summary)
    localization_summary, localization_audit = _localization_three_seed_summary(tables.get("localization", []))
    tables["localization_three_seed_summary"].extend(localization_summary)
    context["localization_three_seed_aggregation"] = localization_audit
    return tables, sources, errors, context


def _skill_modules(skill_root):
    scripts = Path(skill_root) / "scripts"
    if not scripts.exists():
        raise RuntimeError(f"科研可视化工具 scripts directory missing: {scripts}")
    sys.path.insert(0, str(scripts))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import numpy as np
    from setup_style import setup_style
    from export_figure import export_figure
    from profile_data import profile_data, render_report
    from visual_qa import audit_layout, render_preview
    from check_figure import check_figure
    from layout_tools import finalize_figure, add_panel_labels
    setup_style(journal="ieee", lang="en")
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "pdf.fonttype": 42})
    return locals()


def _dataframe(rows, modules):
    frame = modules["pd"].DataFrame(rows)
    text = {"variant", "map", "checkpoint_kind", "cohort", "class_strategy", "family", "direction",
            "name", "condition", "group", "split", "source_file", "result_directory", "checkpoint_path",
            "checkpoint_id", "checkpoint_variant", "input_signature", "scope", "model", "hardware", "device", "dtype",
            "source_type", "reviewers", "confusion_matrix", "run_status", "status", "experiment"}
    for column in frame.columns:
        # Nested provenance is metadata, never a numeric observation. Canonical
        # JSON keeps it hashable for EDA without changing the source tables.
        frame[column] = frame[column].map(
            lambda value: json.dumps(_safe(value), ensure_ascii=False, sort_keys=True)
            if isinstance(value, (list, tuple, dict)) else value)
        if column not in text:
            converted = modules["pd"].to_numeric(frame[column], errors="coerce")
            nonempty = frame[column].notna() & frame[column].astype(str).str.strip().ne("")
            if converted[nonempty].notna().all():
                frame[column] = converted
    return frame


def _ratio_axis(ax, ylabel):
    ax.set_ylim(0, 1.03)
    ax.set_ylabel(ylabel)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.grid(axis="y", linestyle=":", linewidth=.4, alpha=.35)
    # Keep zero/near-zero glyphs whole without moving observations or changing
    # the ratio scale. Draw them over the spine rather than clipping at y=0.
    from matplotlib.collections import PathCollection
    for artist in [*ax.lines, *ax.collections]:
        if artist in ax.lines or isinstance(artist, PathCollection):
            artist.set_clip_on(False)
            artist.set_zorder(max(artist.get_zorder(), 3))


def _short_id(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:10]


def _checkpoint_caption(row):
    """Identify an actual checkpoint; infer a seed only from its path component."""
    path = row.get("checkpoint_path")
    seed_parts = {int(part[5:]) for part in Path(path).parts
                  if part.startswith("seed_") and part[5:].isdigit()} if isinstance(path, str) else set()
    cohort = str(row.get("cohort", "unresolved_provenance"))
    if cohort == "legacy_checkpoint":
        label = "legacy checkpoint"
    elif cohort == "new_training" and len(seed_parts) == 1:
        label = f"new training seed {next(iter(seed_parts))}"
    elif cohort == "new_training":
        label = "new training checkpoint (seed unavailable or ambiguous in checkpoint path)"
    else:
        label = "checkpoint with unresolved provenance"
    identifier = str(row.get("checkpoint_id", ""))
    if len(identifier) == 64 and all(char in "0123456789abcdefABCDEF" for char in identifier):
        label += f", checkpoint SHA256={identifier[:12].lower()}"
    return label


def _contract(name, claim, panels, size, rows, kind, caption):
    return {"id": name, "core_conclusion": claim, "evidence_chain": panels,
            "archetype": "quantitative grid", "backend": "Python", "chart_type": kind,
            "export": {"size_inches": list(size), "dpi": 600, "formats": ["png", "pdf", "svg"],
                       "editable_svg_text": True, "pdf_fonttype": 42, "style": "IEEE-compatible general export"},
            "source_row_count": len(rows), "statistics": caption,
            "review_risks": ["Preserved legacy split; no cross-event/cross-site inference",
                             "Do not pool different checkpoints or class_strategy settings",
                             "Partial runs and exploratory AI scene screening require explicit qualification"]}


class FigureWriter:
    def __init__(self, output_dir, modules):
        self.output = Path(output_dir)
        self.m = modules
        self.figures, self.contracts, self.errors = [], [], []

    def save(self, fig, name, source_rows, claim, panels, kind, caption, size=(7.16, 3.25)):
        """Store data, five-point contract, layout audit, preview and formats.

        Visual review is explicitly pending until an agent inspects the PNG;
        automatic PASS must never be mislabeled as AI visual confirmation.
        """
        base = self.output / "figures" / name
        base.parent.mkdir(parents=True, exist_ok=True)
        source_path = _write_csv(self.output / "figure_source_data" / f"{name}.csv", source_rows)
        contract = _contract(name, claim, panels, size, source_rows, kind, caption)
        contract["source_csv"] = str(source_path)
        self.contracts.append(contract)
        try:
            fig.set_size_inches(*size)
            self.m["finalize_figure"](fig)
            if len([ax for ax in fig.axes if ax.get_subplotspec() is not None]) > 1:
                self.m["add_panel_labels"](fig, style="ieee", x_offset_pt=0, y_offset_pt=2, ha="left")
            self.m["render_preview"](fig, str(self.output / "previews" / f"{name}.png"), dpi=150)
            layout = self.m["audit_layout"](fig)
            if any(severity == "FAIL" for severity, _ in layout):
                raise RuntimeError("Figure failed glyph/layout audit: " + str(layout))
            files = self.m["export_figure"](fig, str(base), formats=["pdf", "svg", "png"],
                      size_inches=size, dpi=600, grayscale_preview=False, tight=False)
            # The skill grayscale helper crops/re-saves the color PNG. Keep the
            # exact-size color export and make only its companion grayscale file.
            from PIL import Image
            gray = base.parent / f"{base.name}_grayscale.png"
            with Image.open(Path(str(base) + ".png")) as bitmap:
                bitmap.convert("L").save(gray, dpi=(600, 600))
            files.append(str(gray))
            audit = []
            for path in files:
                issues, info = self.m["check_figure"](path, min_dpi=600, target_inches=size)
                audit.append({"file": path, "issues": issues, "info": info,
                              "status": "FAIL" if any(s == "FAIL" for s, _ in issues)
                                        else "WARN" if any(s == "WARN" for s, _ in issues) else "PASS"})
            record = {"name": name, "files": files, "caption": caption, "source_csv": str(source_path),
                      "layout_issues": layout, "file_audit": audit, "ai_visual_review": "pending",
                      "preview": str(self.output / "previews" / f"{name}.png")}
            _json(self.output / "figure_audits" / f"{name}.json", record)
            self.figures.append(record)
        except Exception as error:
            self.errors.append({"figure": name, "error": str(error)})
        finally:
            self.m["plt"].close(fig)


def _plot_training(frames, writer):
    outcomes = frames.get("training_outcomes")
    if outcomes is not None and len(outcomes):
        for checkpoint_kind, data in outcomes.groupby("checkpoint_kind", sort=False):
            variants = [v for v in VARIANTS if v in set(data.variant)]
            metrics = [v for v in ("accuracy", "macro_f1", "balanced_accuracy") if v in data]
            if not metrics:
                continue
            fig, axes = writer.m["plt"].subplots(1, len(metrics), figsize=(7.16, 3.3), squeeze=False)
            for metric, ax in zip(metrics, axes.flat):
                error_bounds = [0., 1.03]
                for x, variant in enumerate(variants):
                    group = data[data.variant == variant].sort_values("seed").dropna(subset=[metric])
                    values = group[metric].dropna().to_numpy(dtype=float)
                    offsets = writer.m["np"].linspace(-.12, .12, len(values)) if len(values) > 1 else [0]
                    for i, (offset, value) in enumerate(zip(offsets, values)):
                        marker = {26: "o", 42: "s", 2026: "^"}.get(int(group.iloc[i]["seed"]), MARKERS[i % 4])
                        ax.scatter(x + offset, value, color=COLORS[x], marker=marker, s=20)
                    if len(values) > 1:
                        error_bounds.extend((values.mean() - values.std(ddof=1), values.mean() + values.std(ddof=1)))
                        ax.errorbar(x, values.mean(), yerr=values.std(ddof=1), fmt="_", color="black",
                                    capsize=3, markersize=13, elinewidth=.8)
                    ax.text(x, 1.01, f"n={len(values)}", ha="center", va="bottom", fontsize=7)
                ax.set_xticks(range(len(variants)), [VARIANT_LABEL[v].replace(" ", "\n", 1) for v in variants])
                ax.set_title(metric.replace("_", " ").title())
                _ratio_axis(ax, "Validation score")
                ax.set_ylim(min(error_bounds), max(error_bounds))
                ax.set_xlabel("Backbone variant")
            caption = (f"New training, {checkpoint_kind} checkpoint. Each point is one seed: circle=seed 26, "
                       "square=seed 42, triangle=seed 2026. The black horizontal line is the mean; vertical error bars "
                       "show ± sample SD (ddof=1), only when at least two seeds exist (not SEM or CI). "
                       "Fully completed planned groups have n=3; n is displayed per group. "
                       "Mean±SD bars can extend outside [0,1]; all bar ends are retained. No significance tests. "
                       "Best checkpoints are selected by validation correct count and are "
                       "validation-selected descriptive results; final checkpoints are the fixed terminal epoch. "
                       "Missing seeds are omitted and remain incomplete; partial outcomes are identified in source CSV.")
            writer.save(fig, f"training_{checkpoint_kind}_seed_scores", data.to_dict("records"),
                        "Show actual variation between structural arms across available seeds.",
                        metrics, "individual seed points with mean and SD", caption, (7.16, 3.3))
    history = frames.get("training_history")
    if history is None or not len(history):
        return
    for variant, data in history.groupby("variant", sort=False):
        fig, axes = writer.m["plt"].subplots(1, 2, figsize=(7.16, 3.0))
        for index, (seed, run) in enumerate(data.groupby("seed", sort=True)):
            run = run.sort_values("epoch")
            for col, ax in (("val_accuracy", axes[0]), ("val_loss", axes[1])):
                if col in run:
                    ax.plot(run.epoch, run[col], color=COLORS[index % 4], linestyle=LINES[index % 4],
                            label=f"seed {int(seed)}, e={int(run.epoch.max())}", linewidth=.9)
        _ratio_axis(axes[0], "Validation accuracy")
        axes[1].set_ylabel("Weighted validation CE loss")
        axes[1].set_ylim(bottom=0)
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -0.23), ncol=1)
        epochs = sorted(set(int(v) for v in data.total_epochs.dropna())) if "total_epochs" in data else []
        writer.save(fig, f"learning_curve_{variant}", data.to_dict("records"),
                    "Show validation trajectory and the exact observed stopping epoch for each seed.",
                    ["Validation accuracy over epochs", "Validation loss over epochs"], "learning curves",
                    f"{VARIANT_LABEL.get(variant, variant)}. Curves are individual seeds, without smoothing or interpolation. "
                    f"Configured terminal epochs: {epochs}; no early-stop rule. e in legend is last available epoch. "
                    "Partial curves do not imply completed training. No error bands or significance tests.", (7.16, 3.7))


def _split_results(frame):
    if frame is not None and len(frame):
        for directory, data in frame.groupby("result_directory", sort=False):
            yield directory, data


def _plot_localization(frames, writer):
    for directory, data in _split_results(frames.get("localization")):
        if not {"map", "precision", "recall", "f1"}.issubset(data.columns):
            continue
        for (heat, iou), sub in data.groupby(["heatmap_threshold", "iou_threshold"], dropna=False):
            if "gt_count" in sub and sub.gt_count.fillna(0).sum() == 0:
                fields = [field for field in ("negative_map_false_positive_rate", "negative_classifier_fpr",
                          "negative_gated_map_false_positive_rate") if field in sub and sub[field].notna().any()]
                if not fields:
                    continue
                fig, axes = writer.m["plt"].subplots(1, len(fields), figsize=(7.16, 2.9), squeeze=False)
                for metric, ax in zip(fields, axes.flat):
                    for i, map_name in enumerate(MAPS):
                        group = sub[sub["map"] == map_name]
                        if len(group):
                            ax.scatter([i] * len(group), group[metric], color=COLORS[i], marker=MARKERS[i], s=26)
                    ax.set_xticks(range(len(MAPS)), [MAP_LABEL[v] for v in MAPS], rotation=25)
                    _ratio_axis(ax, {"negative_map_false_positive_rate": "Map-positive image fraction",
                        "negative_classifier_fpr": "Classifier positive fraction",
                        "negative_gated_map_false_positive_rate": "Gated map-positive fraction"}[metric])
                    ax.set_xlabel("Map construction")
                caption = (f"{_checkpoint_caption(sub.iloc[0])}, class_strategy={sub.iloc[0].class_strategy}; "
                           f"retained class0 AI-screened strong-arc group, n={int(sub.image_count.max())}. "
                           "Empty boxes are a computational diagnostic relative to the existing class0 label, not expert "
                           "verified absence of a physical vortex. Report image-positive fractions only; no P/R/F1 "
                           "claim on this all-negative group. Ungated and classifier-gated fractions are distinct. "
                           "One checkpoint, no error bars or significance test.")
                writer.save(fig, f"negative_arc_diagnostic_{_short_id(directory)}", sub.to_dict("records"),
                            "Describe model-positive fractions in the retained class0 strong-arc diagnostic group.",
                            fields, "negative image diagnostic points", caption, (7.16, 2.9))
                continue
            fig, axes = writer.m["plt"].subplots(1, 3, figsize=(7.16, 2.7))
            ordered = [name for name in MAPS if name in set(sub["map"])]
            for metric, ax in zip(("precision", "recall", "f1"), axes):
                for i, map_name in enumerate(ordered):
                    rows = sub[sub["map"] == map_name]
                    ax.scatter([i] * len(rows), rows[metric], color=COLORS[i], marker=MARKERS[i], s=28)
                ax.set_xticks(range(len(ordered)), [MAP_LABEL[v] for v in ordered], rotation=25)
                _ratio_axis(ax, metric.title())
                ax.set_xlabel("Map construction")
            checkpoint, strategy = _checkpoint_caption(sub.iloc[0]), sub.iloc[0].class_strategy
            counts = sorted(set(int(v) for v in sub.image_count.dropna()))
            caption = (f"{checkpoint}; class_strategy={strategy}; heatmap ≥{heat:g}, matching IoU >{iou:g}. "
                       f"Available image counts n={counts}. Metrics pool TP/FP/FN across image boxes; ungated map scores. "
                       "One fixed checkpoint; points compare map constructions, not independent training repetitions. "
                       "SA x SAF versus PSA x SAF is an inference-time PSAM reconstruction contrast; no claim of "
                       "retraining PSAM/SAF/PSA. No error bars or significance test.")
            writer.save(fig, f"map_ablation_{_short_id(directory)}_{heat:g}_{iou:g}", sub.to_dict("records"),
                        "Compare the four map constructions under one explicitly declared checkpoint and protocol.",
                        ["Box precision", "Box recall", "Box F1"], "categorical point comparison", caption, (7.16, 2.7))


def _plot_robustness(frames, writer):
    for table, metric in (("robust_classification", "accuracy"), ("robust_localization", "f1")):
        for directory, data in _split_results(frames.get(table)):
            if not {"family", "value", metric}.issubset(data.columns):
                continue
            fig, axes = writer.m["plt"].subplots(2, 2, figsize=(7.16, 5.7))
            clean = data[data.family == "clean"]
            for family, ax in zip(("noise", "brightness", "contrast", "blur"), axes.flat):
                current = data[data.family == family]
                if "map" in data:
                    groups = [(name, current[current["map"] == name], clean[clean["map"] == name])
                              for name in MAPS if name in set(current["map"])]
                else:
                    groups = [("classification", current, clean)]
                for index, (name, series, baseline) in enumerate(groups):
                    baseline = baseline.copy()
                    baseline["value"] = 1. if family in {"brightness", "contrast"} else 0.
                    points = writer.m["pd"].concat([baseline, series]).sort_values("value")
                    if not len(points):
                        continue
                    ax.plot(points.value, points[metric], color=COLORS[index], marker=MARKERS[index],
                            linestyle=LINES[index], markersize=3, label=MAP_LABEL.get(name, "Classification"))
                ax.set_xlabel({"noise": "Gaussian noise sigma (intensity [0,1])",
                               "brightness": "Brightness multiplier", "contrast": "Contrast multiplier",
                               "blur": "Gaussian blur sigma (resized pixels)"}[family])
                ax.set_title(family.title())
                _ratio_axis(ax, "Classification accuracy" if table.endswith("classification") else "Localization F1")
            if "map" in data:
                axes[0, 0].legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -0.26), ncol=2)
            counts = sorted(set(int(v) for v in data.image_count.dropna()))
            caption = (f"Frozen model: {_checkpoint_caption(data.iloc[0])}, class_strategy={data.iloc[0].class_strategy}; n={counts} images "
                       "per condition. Same image IDs/GT across clean and corrupted conditions. All levels in source data "
                       "are retained; clean is sigma=0 or multiplier=1. Localization F1 pools box TP/FP/FN. Lines guide "
                       "the measured severity response and do not add observations. No retraining or uncertainty bands. "
                       "Paired bootstrap effect estimates, when available, are retained in separate tables.")
            writer.save(fig, f"{table}_{_short_id(directory)}", data.to_dict("records"),
                        "Show frozen-model performance changes as each synthetic perturbation increases.",
                        ["Noise response", "Brightness response", "Contrast response", "Blur response"],
                        "dose response curves", caption, (7.16, 5.7))


def _plot_thresholds(frames, writer):
    for directory, data in _split_results(frames.get("threshold_grid")):
        if not {"map", "heatmap_threshold", "iou_threshold", "f1"}.issubset(data.columns):
            continue
        names = [name for name in MAPS if name in set(data["map"])]
        fig, axes = writer.m["plt"].subplots(2, 2, figsize=(7.16, 5.3), squeeze=False)
        for map_name, ax in zip(names, axes.flat):
            sub = data[data["map"] == map_name]
            grid = sub.pivot(index="iou_threshold", columns="heatmap_threshold", values="f1").sort_index().sort_index(axis=1)
            # pcolormesh produces actual vector cells in PDF/SVG (no bitmap).
            image = ax.pcolormesh(writer.m["np"].arange(len(grid.columns) + 1),
                                 writer.m["np"].arange(len(grid.index) + 1), grid.to_numpy(),
                                 vmin=0, vmax=1, cmap="cividis", shading="flat", rasterized=False)
            ax.set_xticks(writer.m["np"].arange(len(grid.columns)) + .5,
                          [f"{v:g}" for v in grid.columns], rotation=45)
            ax.set_yticks(writer.m["np"].arange(len(grid.index)) + .5, [f"{v:g}" for v in grid.index])
            ax.set_xlabel("Heatmap threshold (>=)")
            ax.set_ylabel("Matching IoU threshold (>)")
            ax.set_title(MAP_LABEL[map_name])
            fig.colorbar(image, ax=ax, label="Pooled localization F1", fraction=.045, pad=.025)
        for ax in list(axes.flat)[len(names):]:
            ax.set_visible(False)
        caption = (f"Diagnostic grid for {_checkpoint_caption(data.iloc[0])}, class_strategy={data.iloc[0].class_strategy}. "
                   "Color scale fixed to [0,1] across panels; blank cells indicate absent combinations, not zero scores. "
                   "Same checkpoint/cache/GT for all cells. This uses the evaluation subset to describe sensitivity; "
                   "the largest value is not selected as a test threshold. No independence or generalization claim.")
        writer.save(fig, f"threshold_grid_{_short_id(directory)}", data.to_dict("records"),
                    "Describe how localization F1 changes jointly with binarization and matching thresholds.",
                    [MAP_LABEL[v] + " threshold surface" for v in names], "vector heatmap", caption, (7.16, 5.3))
        fixed = data[writer.m["np"].isclose(data.iou_threshold, .5)]
        if len(fixed):
            fig, ax = writer.m["plt"].subplots(figsize=(3.5, 3.0))
            for i, name in enumerate(names):
                sub = fixed[fixed["map"] == name].sort_values("heatmap_threshold")
                ax.plot(sub.heatmap_threshold, sub.f1, color=COLORS[i], marker=MARKERS[i],
                        linestyle=LINES[i], markersize=3, label=MAP_LABEL[name])
            _ratio_axis(ax, "Pooled localization F1")
            ax.set_xlabel("Heatmap threshold (>=)")
            ax.axvline(.2, linestyle=":", color=".5", linewidth=.7)
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.24), ncol=2)
            writer.save(fig, f"threshold_iou05_{_short_id(directory)}", fixed.to_dict("records"),
                        "Show binarization sensitivity at the prespecified IoU >0.5 rule.", ["IoU=0.5 slice"],
                        "threshold curves", caption + " Dotted vertical line is the prespecified heatmap threshold 0.2.",
                        (3.5, 3.6))


def _plot_complexity(frames, writer):
    data = frames.get("complexity")
    if data is None or not len(data) or not {"model", "scope", "parameters", "gflops", "median_ms"}.issubset(data.columns):
        return
    # Device, precision, batch, scope and checkpoint cohort must match for a
    # cross-model comparison. Their grouping is never silently discarded.
    data = data.copy()
    # Keep the structural comparison intact; the separately timed serial seeds
    # are repeated measurements of one architecture, not extra ablation arms.
    data["comparison_group"] = data["model"].map(
        lambda name: "structural variants" if str(name) in VARIANTS
        else "serial training seeds" if str(name).startswith("trained_spatial_channel_seed_")
        else "other models")
    grouping = [v for v in ("cohort", "scope", "hardware", "dtype", "batch_size", "input_signature", "comparison_group") if v in data]
    for keys, sub in data.groupby(grouping, dropna=False, sort=False):
        label_keys = keys if isinstance(keys, tuple) else (keys,)
        if sub["comparison_group"].iloc[0] == "structural variants":
            sub = sub.sort_values("model", key=lambda names: names.map({name: index for index, name in enumerate(VARIANTS)}))
        elif sub["comparison_group"].iloc[0] == "serial training seeds":
            sub = sub.sort_values("model", key=lambda names: names.map(lambda name: int(str(name).rsplit("_", 1)[-1])))
        for start in range(0, len(sub), 6):
            chunk = sub.iloc[start:start + 6]
            fig, axes = writer.m["plt"].subplots(1, 3, figsize=(7.16, 3.1))
            for metric, unit, scale, ax in zip(("parameters", "gflops", "median_ms"),
                    ("Parameters (million)", "Counted FLOPs (billion)", "Median latency (ms)"),
                    (1e6, 1., 1.), axes):
                for x, (_, row) in enumerate(chunk.iterrows()):
                    ax.scatter(row[metric] / scale, x, color=COLORS[x % 4], marker=MARKERS[x % 4], s=22)
                labels = [("Serial seed " + str(value).rsplit("_", 1)[-1])
                          if str(value).startswith("trained_spatial_channel_seed_")
                          else VARIANT_LABEL.get(str(value), str(value).replace("_", " ")) for value in chunk.model]
                ax.set_yticks(range(len(chunk)), labels)
                ax.invert_yaxis()
                maximum = float((chunk[metric].astype(float) / scale).max())
                ax.set_xlim(0, maximum * 1.12 if maximum > 0 else 1.)
                ax.set_xlabel(unit)
                ax.grid(axis="x", linestyle=":", linewidth=.4, alpha=.35)
            caption = ("Matched measurement grouping: " + "; ".join(f"{k}={v}" for k, v in zip(grouping, label_keys)) + ". "
                       "FLOPs count matrix/conv multiply-add as 2 operations and fused bias additions, including custom "
                       "attention matrix multiplications. Softmax/GELU/LayerNorm/elementwise/reduction/resize/CPU "
                       "postprocessing are outside FLOP scope. Latency includes exactly the named scope; file I/O, "
                       "decode, resize, normalization and GT matching excluded. No precision or scope pooling. "
                       "Latency medians are over repeated batch-one measurements, not independent model seeds; "
                       "all repetitions/mean/SD/p90 are in source tables.")
            writer.save(fig, f"complexity_{_short_id(keys)}_{start}", chunk.to_dict("records"),
                        "Compare model resource cost only under matching device, input, precision and forward scope.",
                        ["Parameter count", "Declared matrix/conv FLOPs", "Synchronized median latency"],
                        "horizontal resource point comparison", caption, (7.16, 3.1))


def _plot_difficulty(frames, writer):
    for directory, data in _split_results(frames.get("difficulty")):
        for split, sub in data.groupby("split", sort=False):
            ai = any("AI" in str(v) or "ai_" in str(v).lower() for v in sub.get("source_type", []))
            source_type = "AI visual screening: exploratory" if ai else "Reviewed labels: expertise unverified"
            metrics = ("accuracy", "negative_classifier_fpr") if split == "classification" else ("precision", "recall", "f1")
            metrics = [v for v in metrics if v in sub and sub[v].notna().any()]
            if not metrics:
                continue
            fig, axes = writer.m["plt"].subplots(1, len(metrics), figsize=(7.16, 3.25), squeeze=False)
            groups = list(dict.fromkeys(sub.group))
            for metric, ax in zip(metrics, axes.flat):
                for i, (_, row) in enumerate(sub.iterrows()):
                    if _number(row.get(metric)) is None:
                        continue
                    group = groups.index(row.group)
                    map_index = MAPS.index(row["map"]) if row["map"] in MAPS else 0
                    offset = (-.15 + map_index * .1) if split != "classification" else 0
                    ax.scatter(group + offset, row[metric], color=COLORS[map_index], marker=MARKERS[map_index],
                               s=25, label=MAP_LABEL.get(row["map"], "Classification"))
                labels = []
                for name in groups:
                    counts = sorted(set(int(v) for v in sub[sub.group == name].image_count.dropna()))
                    labels.append(name.replace("_", " ") + "\nn=" + "/".join(map(str, counts)))
                ax.set_xticks(range(len(groups)), labels)
                _ratio_axis(ax, metric.replace("_", " ").title())
                ax.set_xlabel("Scene group")
            if split != "classification":
                handles, labels = axes[0, 0].get_legend_handles_labels()
                unique = dict(zip(labels, handles))
                axes[0, 0].legend(unique.values(), unique.keys(), frameon=False, loc="upper center",
                                  bbox_to_anchor=(.5, -.29), ncol=2)
            writer.save(fig, f"difficulty_{split}_{_short_id(directory)}", sub.to_dict("records"),
                        "Describe frozen-model behavior on the explicitly sourced difficulty groups.",
                        [metric.replace("_", " ") for metric in metrics], "difficulty group point comparison",
                        f"{source_type}; {_checkpoint_caption(sub.iloc[0])}; class_strategy={sub.iloc[0].class_strategy}; "
                        f"{split}; groups may overlap, uncertain labels are excluded and remain in the label manifest. "
                        "Labels were screened visually without model outputs; no expert verification is implied. n is image count. "
                        "Localization scores pool box counts. All-negative classification groups report correct fraction and "
                        "classifier false positive fraction relative to the retained class0 labels; they do not establish "
                        "physical absence of a vortex or verified box-level FP. No confidence bars or significance tests.",
                        (7.16, 3.9))


def _planned_training(protocol):
    spec = protocol.get("training", {}) if isinstance(protocol, dict) else {}
    variants = spec.get("variants", protocol.get("variants", list(VARIANTS)))
    seeds = spec.get("seeds", protocol.get("seeds", [26, 42, 2026]))
    return variants, seeds


def _task_progress(tables, protocol):
    variants, seeds = _planned_training(protocol)
    outcomes = tables.get("training_outcomes", [])
    expected = {(v, int(s)) for v in variants for s in seeds}
    completed = {(r["variant"], int(r["seed"])) for r in tables.get("training_progress", [])
                 if r["status"] == "completed" and all(any(
                    o["variant"] == r["variant"] and int(o["seed"]) == int(r["seed"])
                    and o["checkpoint_kind"] == kind for o in outcomes) for kind in ("best", "final"))}
    map_sets = defaultdict(set)
    for row in tables.get("localization", []):
        if (_number(row.get("gt_count")) or 0) > 0:
            map_sets[(row["result_directory"], row.get("class_strategy"))].add(row.get("map"))
    maps_complete = any(set(MAPS) <= values for values in map_sets.values())
    robust_groups = defaultdict(set)
    for table in ("robust_classification", "robust_localization"):
        for row in tables.get(table, []):
            robust_groups[(table, row["result_directory"])].add(row.get("name", row.get("condition")))
    expected_conditions = {"clean", *(f"noise_{v}" for v in (1, 2, 3)),
        *(f"blur_{v}" for v in (1, 2, 3)),
        *(f"{family}_{direction}_{v}" for family in ("brightness", "contrast")
          for direction in ("decrease", "increase") for v in (1, 2, 3))}
    has_robust = all(any(expected_conditions <= names for (name, directory), names in robust_groups.items()
                        if name == table) for table in ("robust_classification", "robust_localization"))
    difficulty = {(r.get("split"), r.get("group")) for r in tables.get("difficulty", [])}
    has_difficulty = {("localization", "weak_vortex"), ("localization", "strong_arc_background"),
                      ("classification", "strong_arc_background")} <= difficulty
    grids = defaultdict(set)
    for row in tables.get("threshold_grid", []):
        grids[row["result_directory"]].add((row.get("map"), _number(row.get("heatmap_threshold")),
                                           _number(row.get("iou_threshold"))))
    expected_grid = {(name, round(h * .05, 2), round(i * .1, 1)) for name in MAPS for h in range(1, 11) for i in range(1, 10)}
    has_grid = any(expected_grid <= values for values in grids.values())
    complexity_models = {r.get("model") for r in tables.get("complexity", [])
                         if r.get("scope") == "classification_forward"}
    return {"task1": {"status": "complete" if expected <= completed and maps_complete else "partial",
                       "completed_training_runs": len(expected & completed), "planned_training_runs": len(expected),
                       "missing_training_runs": sorted(expected - completed), "four_map_results_available": maps_complete,
                       "alternating_scope": "serial spatial-to-channel dependency versus parallel branches within each Block2"},
            "task2": {"status": "partial" if not has_robust or not has_difficulty else "results_available",
                       "synthetic_tables_available": has_robust, "difficulty_groups_available": has_difficulty,
                       "annotation_limit": "AI screening is exploratory, not expert annotation; verify condition completion manifests"},
            "task3": {"status": "skipped", "reason": "Explicit user instruction"},
            "task4": {"status": "complete" if expected <= completed and has_grid else "partial",
                       "threshold_grid_available": has_grid, "training_seed_suite_complete": expected <= completed,
                       "grid_limit": "Diagnostic sensitivity, no evaluation-set threshold selection"},
            "task5": {"status": "results_available" if set(variants) <= complexity_models else "partial",
                       "classification_models_measured": sorted(str(v) for v in complexity_models),
                       "missing_structural_models": sorted(set(variants) - complexity_models)}}


def _fmt(value, ratio=False):
    numeric = _number(value)
    if numeric is None:
        return "未完成 / 不适用"
    return f"{numeric * 100:.2f}%" if ratio else f"{numeric:.4f}"


def _table_markdown(rows, columns):
    if not rows:
        return "尚无真实结果，未生成空表。\n"
    headers = [label for key, label, ratio in columns]
    text = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        cells = []
        for key, label, ratio in columns:
            value = row.get(key)
            cell = _fmt(value, ratio) if ratio is not None else str(value if value is not None else "—")
            cells.append(cell.replace("|", "\\|").replace("\n", " "))
        text.append("| " + " | ".join(cells) + " |")
    return "\n".join(text) + "\n"


def _report_text(root, output, protocol, status, tables, sources, errors, writer):
    now = datetime.now(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S Asia/Shanghai")
    lines = ["# 补充实验：任务 1、2、4、5", "", f"生成时间：{now}。结果根目录：`{root}`。", "",
             "本报告仅从真实落盘结果生成，运行中和缺失项均明确列出。现有训练/验证划分按用户指示保留；"
             "指标是在该 legacy split 下的描述性结果，同源帧和增强版本可能相关，不能当作独立事件或跨站证据。"
             "任务 3（跨年、跨事件、跨站泛化）按用户指示跳过。未修改原论文、原模型源代码或输入数据。", "",
             "定位仅使用现有本地 39 幅图像、45 个原始框开展诊断，不是原论文 150 图定位集的复现。", "",
             "结构对照使用原 Block2 残差语义；Serial S+C 与 Parallel S+C 只比较块内 spatial→channel 的串行依赖，"
             "不能概括所有交替架构。PSAM/PSA/SAF/Coupling 的四图对照使用冻结权重重建推理图；"
             "不代表已经训练删除这些模块后的网络。", "", "## 完成情况", "",
             _table_markdown([{ "task": key, **value} for key, value in status.items()],
               [("task", "任务", None), ("status", "状态", None)]),
             f"结构训练完整落盘：{status['task1']['completed_training_runs']}/{status['task1']['planned_training_runs']} 组。"
             "完整组必须同时有完成状态及 best/final 的严格重载指标。", "",
             "详细状态见 [report_status.json](report_status.json)，管线进度原样快照见 "
             "[pipeline_status_snapshot.json](pipeline_status_snapshot.json)。结果可用不等于所有计划水平已经完成；"
             "各实验 completion.json 的确切样本量与强度数保存在源目录和结果清单。", "", "## 结构消融与随机种子", ""]
    outcomes = tables.get("training_outcomes", [])
    lines.append(_table_markdown(outcomes, [("variant", "结构", None), ("seed", "种子", None),
        ("checkpoint_kind", "权重", None), ("checkpoint_epoch", "Epoch", None),
        ("accuracy", "Accuracy", True), ("macro_f1", "Macro F1", True),
        ("balanced_accuracy", "Balanced accuracy", True), ("run_status", "状态", None)]))
    aggregate = tables.get("training_aggregate", [])
    if aggregate:
        lines.extend(["", "各结构已完成 seed 的汇总（n 可能尚未达到计划 3 个；SD 为样本标准差）：", "",
            _table_markdown(aggregate, [("variant", "结构", None), ("checkpoint_kind", "权重", None),
               ("n_seeds", "n seeds", None), ("seeds", "种子", None), ("accuracy_mean", "Acc 均值", True),
               ("accuracy_std", "Acc SD", True), ("macro_f1_mean", "Macro F1 均值", True),
               ("macro_f1_std", "Macro F1 SD", True)])])
    classification_differences = {}
    for kind in ("best", "final"):
        arms = {row["variant"]: row for row in aggregate if row.get("checkpoint_kind") == kind}
        if all(name in arms and _number(arms[name].get("n_seeds")) == 3 for name in VARIANTS):
            details = "；".join(f"{VARIANT_LABEL[name]} {float(arms[name]['accuracy_mean']) * 100:.2f}"
                                 f"±{float(arms[name]['accuracy_std']) * 100:.2f}%" for name in VARIANTS)
            lines.extend([f"{kind} 分类 Accuracy（均值±样本 SD，n=3）：{details}。", ""])
            classification_differences[kind] = (float(arms["parallel_spatial_channel"]["accuracy_mean"])
                                                - float(arms["spatial_channel"]["accuracy_mean"])) * 100
    if len(classification_differences) == 2 and all(value > 0 for value in classification_differences.values()):
        lines.extend(["当前 Parallel S+C 的 best/final Accuracy 均值分别比 Serial S+C 高 "
                      f"{classification_differences['best']:.2f}/{classification_differences['final']:.2f} 个百分点，"
                      "结果不支持宣称串行结构优于并行结构。三个 seed 只描述训练波动，未提供显著性检验，"
                      "不能据此保证模型优越或跨年、跨事件、跨站泛化。", ""])
    lines.extend(["训练点图保留每个 seed；n≥2 才给均值±样本 SD，不将三个 seed 当作大量独立数据。"
                  "best 在验证集上按正确数选择，因此不能当作无偏测试成绩；final 是预定末轮权重。", "",
                  "## 四种定位图与消融", ""])
    if tables.get("training_unverified_outcomes"):
        lines[-2:-2] = ["", "存在未通过报告验证门槛的训练指标文件，保留在 "
                       "[training_unverified_outcomes.csv](tables/training_unverified_outcomes.csv)，"
                       "未计入种子点图、均值或 SD。有效指标需完成状态、预定末轮、严格重载与权重哈希一致。", ""]
    all_loc = [{**row, "checkpoint_identity": _checkpoint_caption(row)}
               for row in tables.get("localization", [])]
    loc = [row for row in all_loc if (_number(row.get("gt_count")) or 0) > 0]
    lines.append(_table_markdown(loc, [("cohort", "权重来源", None),
        ("checkpoint_identity", "权重身份（seed / SHA）", None), ("class_strategy", "类别策略", None),
        ("map", "图", None), ("image_count", "n 图像", None), ("heatmap_threshold", "阈值", None),
        ("iou_threshold", "IoU", None), ("precision", "P", True), ("recall", "R", True), ("f1", "F1", True)]))
    lines.extend(["P/R/F1 先汇总框级 TP/FP/FN，再计算比率；主指标不使用分类门控。门控指标保留在完整 CSV。"
                  "fixed 与 predicted 类别策略、历史 legacy checkpoint 与新训练权重分别报告，不混合求平均。", ""])
    localization_aggregate = tables.get("localization_three_seed_summary", [])
    if localization_aggregate:
        display = [{**row, **{metric + "_mean_sd":
                   f"{row[metric + '_mean'] * 100:.2f}±{row[metric + '_std'] * 100:.2f}%"
                   for metric in ("precision", "recall", "f1")}} for row in localization_aggregate]
        lines.extend(["新 Serial S+C 的 clean、fixed vortex class 1 三 seed 定位汇总：", "",
            _table_markdown(display, [("map", "定位图", None), ("n_seeds", "n seeds", None),
                ("image_count_per_seed", "每 seed 图像", None), ("gt_count_per_seed", "每 seed GT 框", None),
                ("precision_mean_sd", "P 均值±SD", None), ("recall_mean_sd", "R 均值±SD", None),
                ("f1_mean_sd", "F1 均值±SD", None)]),
            "只纳入 seeds 26、42、2026 的新 Serial S+C、clean、fixed target class 1、热图阈值≥0.2、"
            "IoU>0.5、无分类门控主指标；三个模型的输入图像/GT 清单哈希一致。先在每个 seed 内汇总框级"
            " TP/FP/FN 计算 P/R/F1，再对三个 seed 计算等权均值和样本 SD（ddof=1，n=3）。"
            "SD 描述模型 seed 间差异，非图像采样置信区间；三个模型共用同一 39 图、45 框，不能当作 117 张独立测试图。"
            "不混入 legacy、predicted-class 或强弧全负空框诊断。数值及真实来源见 "
            "[localization_three_seed_summary.csv](tables/localization_three_seed_summary.csv)。", ""])
    else:
        lines.extend(["尚未具备完整且可比的三 seed clean fixed-vortex 定位汇总；不以历史权重或不同类别策略填补。", ""])
    lines.extend(["## 扰动鲁棒性", ""])
    for table, title in (("robust_classification", "分类"), ("robust_localization", "定位")):
        rows = tables.get(table, [])
        lines.append(f"{title}真实汇总行数：{len(rows)}。" if rows else f"{title}扰动结果尚未落盘。")
        if rows:
            lines.append(f"完整水平和各指标见 [tables/{table}.csv](tables/{table}.csv)。")
    lines.extend(["", "四类扰动对相同图片配对，冻结模型，不增加训练样本来替代鲁棒性检验。噪声 σ 以 [0,1] 灰度计；"
                  "亮度/对比度用乘子；Gaussian blur σ 以 resize 后像素计。分类 accuracy 与定位 F1 分别绘制。"
                  "paired bootstrap 如有结果只描述重采样图像差异，未校正事件相关性，不能推导跨事件泛化。", "",
                  "## Weak vortex / Strong arc 场景", ""])
    difficulty = [{**row, "checkpoint_identity": _checkpoint_caption(row)}
                  for row in tables.get("difficulty", [])]
    lines.append(_table_markdown(difficulty, [("split", "评价", None),
        ("checkpoint_identity", "权重身份（seed / SHA）", None), ("group", "场景组", None),
        ("map", "图/分类", None), ("image_count", "n 图像", None), ("accuracy", "Accuracy", True),
        ("negative_classifier_fpr", "负类分类误报率", True), ("precision", "P", True),
        ("recall", "R", True), ("f1", "F1", True), ("source_type", "标注来源", None)]))
    lines.extend(["场景标签由 AI 实际读图筛选，属于探索性分组，不能写成专家标注。弱目标按 GT 内局部纹理强弱判读，"
                  "强弧按 GT 外竞争背景判读；不确定项不纳入正分组。分组允许重叠。全负强弧分类组只有原有 class0 "
                  "身份，报告负类正确率和分类误报率，不推断物理上没有涡旋，不把它视为已标注空框的定位测试集。", "",
                  "## 阈值、IoU 与稳定性", ""])
    negative_rows = [row for row in all_loc if (_number(row.get("gt_count")) or 0) == 0]
    if negative_rows:
        insert = ["", "全负强弧的空框计算诊断仅报告图片级触发比例，不能作为专家核验的定位 FP；"
                  "全负组 P/R/F1 不用于检测性能结论。", "",
                  _table_markdown(negative_rows, [("cohort", "来源", None),
                    ("checkpoint_identity", "权重身份（seed / SHA）", None), ("map", "图", None),
                    ("negative_image_count", "n 负类图", None),
                    ("negative_map_false_positive_rate", "无门控图触发比例", True),
                    ("negative_classifier_fpr", "分类器判正比例", True),
                    ("negative_gated_map_false_positive_rate", "分类门控后图触发比例", True)])]
        # Insert before the sensitivity section, preserving report argument order.
        lines[-2:-2] = insert
    grid = tables.get("threshold_grid", [])
    lines.append(f"已落盘阈值网格汇总 {len(grid)} 行。" if grid else "阈值网格尚未落盘。")
    lines.extend(["热图固定色标 [0,1]，展示所有已计算的阈值×IoU组合。IoU=0.5切片展示图阈值敏感性。"
                  "默认热图阈值 0.2 和严格 IoU>0.5；不能在当前评价集最大 F1 处挑阈值再声称测试性能提高。"
                  "random seeds 必须由独立训练产生；只改变推理随机数不等于训练稳定性。", "",
                  "## 参数量、FLOPs 与推理时间", ""])
    lines.append(_table_markdown(tables.get("complexity", []), [("cohort", "来源", None), ("model", "模型", None),
        ("scope", "耗时范围", None), ("parameters", "Params", None), ("gflops", "GFLOPs", False),
        ("median_ms", "Median ms", False), ("mean_ms", "Mean ms", False), ("std_ms", "SD ms", False),
        ("repetition_count", "重复数", None), ("hardware", "硬件", None)]))
    lines.extend(["FLOPs 采用矩阵/卷积乘加=2及融合 bias 加法口径，包括自定义注意力矩阵乘法；"
                  "softmax、GELU、LayerNorm、逐元素操作、reduction、resize、CPU后处理不在该 FLOP 范围。"
                  "这不是所有标量算子的总 FLOPs。推理计时分 classification forward、四图 forward、"
                  "forward+选定图的 CPU 后处理；不混合范围、硬件、输入、精度、batch size。"
                  "文件读取、解码、resize、normalize 和 GT matching 不计入。", "", "## 数据剖析与图表审计", "",
                  f"读取 {len(sources)} 个真实源文件；EDA 覆盖各表列类型、缺失率、分组 n、分布、异常值和相关性。"
                  "完整源文件哈希见 [source_manifest.json](source_manifest.json)，EDA 见 `eda/`。", "",
                  "每图保留五点契约、所画 CSV、600 DPI PNG、PDF、可编辑 SVG、灰度预览、布局检查及逐文件检查。"
                  "程序检查通过不能代替 AI 读图；未经实际检查的预览明确标为 pending，完成视觉复核后见 visual_review.json。", ""])
    for figure in writer.figures:
        lines.extend([f"### {figure['name']}", "", f"![{figure['name']}](figures/{figure['name']}.png)", "",
                      figure["caption"], ""])
    if not writer.figures:
        lines.extend(["尚无可绘制的真实结果，未生成示例曲线或虚构图。", ""])
    if errors or writer.errors:
        lines.extend(["## 读取/绘图待处理项", "", "```json", json.dumps(_safe(errors + writer.errors), ensure_ascii=False, indent=2), "```", ""])
    return "\n".join(lines)


def generate_report(results_root, output_dir, protocol=None):
    """Create a reproducible partial/final Markdown report and scientific plots.

    protocol may be a dict or a JSON path. This function does not install any
    dependencies. Missing plotting runtime is recorded and fails rendering;
    standard-library collection still creates an honest partial report.
    """
    root, output = Path(results_root).resolve(), Path(output_dir).resolve()
    if output == root:
        raise ValueError("Report output must be a dedicated subdirectory, not the result root")
    output.mkdir(parents=True, exist_ok=True)
    if protocol is None:
        protocol = _load_json(root / "protocol.json", {})
    elif not isinstance(protocol, dict):
        protocol = _load_json(protocol, {})
    protocol = protocol or {}
    tables, sources, errors, context = collect_results(root, output)
    _json(output / "protocol_snapshot.json", protocol)
    _json(output / "pipeline_status_snapshot.json", _load_json(root / "pipeline_status.json", {"status": "not_available"}))
    for name, rows in tables.items():
        _write_csv(output / "tables" / f"{name}.csv", rows)
    _json(output / "source_manifest.json", {"sources": sources, "read_errors": errors, "result_context": context,
          "exclusions": [{"rule": "skip report output subtree", "reason": "avoid reading previous derived tables"},
                         {"rule": "skip child localization summary when parent combined robustness table exists",
                          "reason": "same measurements already represented once"},
                         {"rule": "training aggregate recomputed from completed, strict-reloaded hash-verified checkpoints",
                          "reason": "failed/unfinished metrics and stale upstream aggregates cannot establish seed stability",
                          "verified_metric_rows": len(tables.get("training_outcomes", [])),
                          "unverified_metric_rows": len(tables.get("training_unverified_outcomes", []))}],
          "input_observations_modified": False})
    progress = _task_progress(tables, protocol)
    modules = None
    try:
        if any(tables.values()):
            modules = _skill_modules(protocol.get("figure_skill_root", str(DEFAULT_SKILL)))
    except (ImportError, RuntimeError, OSError) as error:
        errors.append({"stage": "Python scientific plotting runtime", "error": str(error),
                       "rendering": "blocked; no substitute backend or fabricated plots"})
    writer = FigureWriter(output, modules or {})
    if modules:
        frames = {name: _dataframe(rows, modules) for name, rows in tables.items() if rows}
        for name, frame in frames.items():
            groups = [column for column in ("variant", "checkpoint_kind", "cohort", "class_strategy", "map", "family", "scope", "group")
                      if column in frame and frame[column].nunique(dropna=True) <= 20]
            try:
                info = modules["profile_data"](frame, group_cols=groups[:3])
                _json(output / "eda" / f"{name}.json", info)
                (output / "eda" / f"{name}.md").write_text(modules["render_report"](info), encoding="utf-8")
            except Exception as error:
                errors.append({"stage": "EDA", "table": name, "error": str(error)})
        # The observed-data EDA is always written before contracts/plotting.
        for plotter in (_plot_training, _plot_localization, _plot_robustness, _plot_thresholds,
                        _plot_complexity, _plot_difficulty):
            try:
                plotter(frames, writer)
            except Exception as error:
                writer.errors.append({"plotter": plotter.__name__, "error": str(error)})
    _json(output / "figure_contracts.json", writer.contracts)
    _json(output / "figure_audit.json", {"figures": writer.figures, "errors": writer.errors,
        "visual_review_required": True, "review_status": "pending" if writer.figures else "no_real_figures_yet"})
    status = {**progress, "source_file_count": len(sources), "figure_count": len(writer.figures),
              "read_or_render_errors": errors + writer.errors,
              "visual_qa": "pending" if writer.figures else "no_real_figures_yet",
              "pipeline_completion_is_not_inferred_from_report_generation": True}
    _json(output / "report_status.json", status)
    text = _report_text(root, output, protocol, progress, tables, sources, errors, writer)
    (output / "补充实验报告.md").write_text(text, encoding="utf-8")
    return {"report": str(output / "补充实验报告.md"), "status": status,
            "previews": [v["preview"] for v in writer.figures], "figures": writer.figures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", default=str(DEFAULT_ROOT))
    parser.add_argument("--output-dir")
    parser.add_argument("--protocol")
    args = parser.parse_args()
    output = args.output_dir or str(Path(args.results_root) / "report")
    result = generate_report(args.results_root, output, args.protocol)
    print(json.dumps({"report": result["report"], "figure_count": len(result["figures"]),
                      "task_progress": {k: v for k, v in result["status"].items() if k.startswith("task")}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
