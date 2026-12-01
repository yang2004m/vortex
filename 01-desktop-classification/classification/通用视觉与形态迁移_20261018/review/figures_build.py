"""CPU-only, factual figures from the frozen transfer pilot. No model inference.

--prepare reads no evaluation predictions and writes review/figures_* only.
--render requires the pipeline's completed-computation status and final lock.
All plotting helpers are imported from the experiment's frozen utils copy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
import numpy as np
from PIL import Image

ROOT = Path(__file__).absolute().parents[1]
REVIEW = ROOT / "review"
ARMS = ("G0A0", "G1A0", "G0A1", "G1A1")
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7")
MARKERS = ("o", "s", "^", "D")
STYLES = ("-", "--", "-.", ":")
FIGURES = []
RENDER_IDS = None
sys.path.insert(0, str(ROOT / "utils/figure_tools"))
sys.path.insert(0, str(ROOT / "code"))


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"),
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_entry(path):
    path = Path(path)
    # Historical diagnostic images remain in the original read-only data root.
    name = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
    return {"path": name, "sha256": sha(path), "bytes": path.stat().st_size}


def verify_extension_binding():
    paths = list(REVIEW.glob("figures_extension_binding*.json"))
    if not paths:
        raise RuntimeError("Independent figure extension binding is required")
    revisions = [(read(path).get("revision", 1), path) for path in paths]
    _, path = max(revisions, key=lambda item: item[0])
    for entry in read(path)["sources"]:
        source = Path(entry["path"])
        source = source if source.is_absolute() else ROOT / source
        if sha(source) != entry["sha256"]:
            raise RuntimeError(f"Changed bound figure source: {source}")
    return path


def write_csv(path, rows):
    cols = list(dict.fromkeys(key for row in rows for key in row))
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, cols, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    Path(path).write_text(stream.getvalue(), encoding="utf-8-sig", newline="")


def source_npz(path, rows, arrays=None):
    values = {"rows_json": np.asarray([json.dumps(r, ensure_ascii=False, allow_nan=False) for r in rows])}
    for key in dict.fromkeys(k for row in rows for k in row):
        data = [row.get(key) for row in rows]
        if data and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data):
            values[key] = np.asarray(data)
    values.update(arrays or {})
    np.savez_compressed(path, **values)


def sequence(arm):
    path = ROOT / f"results/training/screen/{arm}/seed_2026/sample_sequence.json"
    return read(path), path


def sampled_counts(external, aurora):
    """Pool, sampled unique and draws are separate factual quantities."""
    rows = []
    for arm in ARMS:
        entries, _ = sequence(arm)
        raw = [v for entry in entries for v in entry.get("raw_indices", [])]
        rows.append(dict(arm=arm, stream="detection", domain="synthetic", pool_size=None,
                         sampled_unique=len(set(raw)), image_draws=len(raw), optimizer_steps=len(entries)))
        for stream in ("common_public", "domain"):
            selected = [v for entry in entries for v in entry.get(stream, {}).get("indices", [])]
            if stream == "common_public":
                domains = sorted({r["domain"] for r in external})
                for domain in domains:
                    indices = [int(i) for i in selected if external[int(i)]["domain"] == domain]
                    rows.append(dict(arm=arm, stream=stream, domain=domain,
                                     pool_size=sum(r["domain"] == domain for r in external),
                                     sampled_unique=len(set(indices)), image_draws=len(indices), optimizer_steps=len(entries)))
            elif arm[3] == "1":
                rows.append(dict(arm=arm, stream=stream, domain="aurora_unlabeled", pool_size=len(aurora),
                                 sampled_unique=len(set(selected)), image_draws=len(selected), optimizer_steps=len(entries)))
            else:
                indices = [int(v) for entry in entries for v in entry.get(stream, {}).get("raw_indices", [])]
                rows.append(dict(arm=arm, stream=stream, domain="synthetic_auxiliary", pool_size=None,
                                 sampled_unique=len(set(indices)), image_draws=len(indices), optimizer_steps=len(entries)))
    return rows


def luma_stats(array):
    if array.ndim == 3 and array.shape[0] == 3:
        array = np.moveaxis(array, 0, -1)
    rgb = np.asarray(Image.fromarray(np.round(np.clip(array, 0, 1) * 255).astype(np.uint8)).resize(
        (224, 224), Image.Resampling.BILINEAR), np.float64) / 255
    luma = rgb @ np.asarray([.2126, .7152, .0722])
    return float(luma.mean()), float(luma.std())


def numeric_profile(rows):
    result = {}
    for key in dict.fromkeys(k for row in rows for k in row):
        vals = [r.get(key) for r in rows]
        present = [v for v in vals if v is not None]
        item = {"n": len(vals), "missing": len(vals) - len(present), "missing_fraction": (len(vals) - len(present)) / max(len(vals), 1)}
        if present and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in present):
            a = np.asarray(present, float)
            q = np.quantile(a, [.25, .5, .75])
            sd = a.std()
            item.update(type="numeric", minimum=float(a.min()), maximum=float(a.max()), mean=float(a.mean()),
                        median=float(q[1]), q25=float(q[0]), q75=float(q[2]),
                        skewness=float(np.mean(((a-a.mean()) / sd)**3)) if sd else 0.,
                        tukey_outlier_count=int(((a < q[0]-1.5*(q[2]-q[0])) | (a > q[2]+1.5*(q[2]-q[0]))).sum()))
        else:
            item.update(type="categorical", categories=dict(Counter(str(v) for v in present)))
        result[key] = item
    return result


def prepare():
    """Fixed, outcome-independent input EDA. No evaluation JSON is opened."""
    from synthetic import generate_sample
    import cv2
    cv2.setNumThreads(1)
    external = read(ROOT / "data/external_manifest.json")["records"]
    aurora = read(ROOT / "data/aurora_manifest.json")["records"]
    diag = read(ROOT / "data/diagnostic_manifest.json")["groups"]
    entries, sequence_path = sequence("G0A0")
    raw_indices = [i for row in entries for i in row["raw_indices"]]
    # Sample the complete reference arm's actual 6000 detector exposures before reading outcomes.
    if len(raw_indices) != 6000:
        raise RuntimeError("Preparation requires complete reference exposure log")
    selected_positions = np.linspace(0, len(raw_indices)-1, 128, dtype=int)
    appearance, morphology, selected = [], [], []
    for pos in selected_positions:
        raw_index = raw_indices[int(pos)]
        sample = generate_sample(raw_index, split="train", base_seed=2026)
        target_families = {v["family"] for v in sample["meta"]["instances"] if v["is_target"]}
        if not target_families.issubset({"log_spiral"}):
            raise RuntimeError("Logged training index violates target family filter")
        mean, contrast = luma_stats(sample["image"])
        identity = f"train_raw_{raw_index}"
        appearance.append(dict(id=identity, domain="synthetic_train", mean_luma=mean, rms_contrast=contrast,
                               width=224, height=224, raw_index=raw_index, source_sha256=hashlib.sha256(sample["image"].tobytes()).hexdigest()))
        selected.append(dict(id=identity, exposure_position=int(pos), raw_index=raw_index,
                             synthetic_seed=sample["meta"]["seed"], source_sequence_sha256=sha(sequence_path)))
        morphology.extend(meta_rows(sample["meta"], "train", identity))
    a_entries, _ = sequence("G0A1")
    actual_aurora_indices = sorted({int(i) for row in a_entries for i in row.get("domain", {}).get("indices", [])})
    a_rows = sorted([aurora[i] for i in actual_aurora_indices], key=lambda r: (r["sha256"], r["path"]))[:128]
    p_indices = sorted({int(i) for row in entries for i in row.get("common_public", {}).get("indices", [])})
    for row in [external[i] for i in p_indices] + a_rows:
        path = Path(row["path"])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise RuntimeError(f"Changed appearance input: {path}")
        with Image.open(io.BytesIO(raw)) as image:
            array = np.asarray(image.convert("RGB"), np.float32) / 255
            mean, contrast = luma_stats(array)
        appearance.append(dict(id=path.stem, domain=row["domain"], mean_luma=mean, rms_contrast=contrast,
                               width=row["width"], height=row["height"], source_sha256=row["sha256"], path=str(path)))
    counts = sampled_counts(external, aurora)
    write_csv(REVIEW / "figures_appearance.csv", appearance)
    write_csv(REVIEW / "figures_train_morphology.csv", morphology)
    write_json(REVIEW / "figures_fixed_input_selection.json", {
        "status": "selected_without_opening_evaluation_predictions", "train_selection": "128 equally spaced positions of actual G0A0 6000 detector draws",
        "aurora_selection": "128 smallest (source SHA,path) among actually sampled unique G0A1 adaptation inputs",
        "public_selection": "all unique actually sampled G0A0 common public inputs", "synthetic": selected,
        "aurora_source_sha256": [r["sha256"] for r in a_rows], "public_indices": p_indices})
    profile = {"created_utc": datetime.now(timezone.utc).isoformat(), "status": "prepared_before_evaluation_read",
        "pool_counts": {"galaxy_zoo2": sum(r["domain"] == "galaxy_zoo2" for r in external),
                        "digital_typhoon": sum(r["domain"] == "digital_typhoon" for r in external),
                        "aurora_unlabeled_eligible": len(aurora), "original_train": 4380, "original_validation_not_trained": 1095,
                        "historical_positive_images": len(diag["positive"]), "historical_positive_boxes": sum(len(r["boxes"]) for r in diag["positive"]),
                        "historical_nonexpert_negative_images": len(diag["negative"])},
        "sampling_observed_at_preparation": counts, "appearance_group_n": dict(Counter(r["domain"] for r in appearance)),
        "appearance_profile": numeric_profile(appearance), "train_morphology_profile": numeric_profile(morphology),
        "appearance_pearson_descriptive": {d: float(np.corrcoef([[r[k] for r in appearance if r["domain"] == d] for k in ("mean_luma", "rms_contrast")])[0, 1]) for d in sorted({r["domain"] for r in appearance})},
        "interpretation_limits": ["Appearance subset is descriptive, not a representative population sample", "Generator geometry is not real vortex ontology", "No geometric predictions or intervention experiments were saved", "Single seed, no between-run uncertainty estimate"]}
    write_json(REVIEW / "figures_eda.json", profile)
    print(json.dumps({"prepared": True, "appearance_n": len(appearance), "morphology_n": len(morphology), "groups": profile["appearance_group_n"]}))


def meta_rows(meta, split, identity):
    rows = []
    for v in meta["instances"]:
        box = v["visible_box"]
        rows.append(dict(id=identity, split=split, family=v["family"], is_target=v["is_target"],
                         visible_turn_degrees=math.degrees(v["visible_turn_radians"]), visible_fraction=v["visible_fraction"],
                         visible_components=v["visible_components"], box_area_fraction=(box[2]-box[0])*(box[3]-box[1])/meta["size"]**2,
                         box_width_fraction=(box[2]-box[0])/meta["size"], box_height_fraction=(box[3]-box[1])/meta["size"],
                         radius_change_fraction=v["visible_radius_change_fraction"]))
    return rows


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def ecdf(ax, values, label, color, style="-", marker=None):
    values = np.sort(np.asarray(values, float))
    if not len(values):
        raise ValueError(f"No observations for {label}")
    ax.step(values, np.arange(1, len(values)+1)/len(values), where="post", label=label, color=color,
            linestyle=style, marker=marker, markevery=max(len(values)//6, 1), markersize=3)


def setup():
    import matplotlib.pyplot as plt
    from setup_style import setup_style
    setup_style(journal="nature", lang="en", use_sciplots=False)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                         "figure.constrained_layout.use": False, "font.size": 8, "axes.labelsize": 8,
                         "axes.titlesize": 9, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                         "legend.fontsize": 7.5, "axes.unicode_minus": False, "svg.fonttype": "none", "pdf.fonttype": 42})


def chart(nrows=1, ncols=1, height=3.6):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.2, height), squeeze=False)
    fig.subplots_adjust(left=.09, right=.97, top=.84, bottom=.20, wspace=.40, hspace=.65)
    for i, ax in enumerate(axes.flat):
        ax.set_title(chr(97+i), loc="left", fontweight="bold")
    return fig, axes


def finish(fig, identity, category, questions, rows, sources, caption, arrays=None):
    import matplotlib.pyplot as plt
    from visual_qa import audit_layout
    from export_figure import export_figure
    if RENDER_IDS is not None and identity not in RENDER_IDS:
        plt.close(fig)
        return
    output = ROOT / "figures"
    (output / "source").mkdir(parents=True, exist_ok=True)
    (output / "_preview").mkdir(exist_ok=True)
    fig.text(.5, .965, identity.replace("_", " "), ha="center", va="top", fontsize=10)
    fig.text(.5, .025, caption, ha="center", va="bottom", fontsize=7, linespacing=1.3)
    issues = audit_layout(fig)
    if any(level == "FAIL" for level, _ in issues):
        raise RuntimeError(f"Glyph failure: {identity}: {issues}")
    csv_path, npz_path = output / "source" / f"{identity}.csv", output / "source" / f"{identity}.npz"
    write_csv(csv_path, rows)
    source_npz(npz_path, rows, arrays)
    paths = export_figure(fig, str(output / identity), formats=["png", "pdf", "svg"], dpi=300,
                          size_inches=tuple(fig.get_size_inches()), grayscale_preview=False, tight=False)
    gray = output / "_preview" / f"{identity}_grayscale.png"
    with Image.open(output / f"{identity}.png") as image:
        image.convert("L").save(gray, dpi=(300, 300))
    paths.append(str(gray))
    FIGURES.append({"id": identity, "category": category, "questions": questions,
        "source_files": [file_entry(p) for p in dict.fromkeys([*sources, csv_path, npz_path])],
        "exports": [file_entry(p) for p in paths], "color_path": str((output/f"{identity}.png").relative_to(ROOT)),
        "grayscale_path": str(gray.relative_to(ROOT)), "caption": caption, "layout_issues": issues,
        "statistics": "descriptive single-seed observations; no error bars or significance testing", "dpi": 300,
        "visual_review_status": "pending_independent_actual_color_and_grayscale_read"})
    plt.close(fig)


def raw_figures():
    external = read(ROOT / "data/external_manifest.json")["records"]
    aurora = read(ROOT / "data/aurora_manifest.json")["records"]
    counts = sampled_counts(external, aurora)
    fig, axes = chart(1, 2, 4.4)
    pools = [("Galaxy convenience", 32), ("Typhoon convenience", 31), ("Aurora eligible", 4380),
             ("Original val unused", 1095), ("Historical positive", 39), ("Nonexpert negative", 40)]
    ax = axes[0, 0]
    for i, (name, n) in enumerate(pools):
        ax.plot(n, i, "o", color="#222222"); ax.annotate(str(n), (n, i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7)
    ax.set(yticks=range(len(pools)), yticklabels=[p[0] for p in pools], xscale="log", xlim=(20, 10000), xlabel="Eligible / diagnostic images (log scale)")
    ax.invert_yaxis()
    ax = axes[0, 1]; ax.axis("off")
    ax.set_title("b", loc="left", x=.04, pad=8, fontweight="bold")
    # Exact observed sample counts, not the eligible pool.
    table_rows = [[r["arm"], {"galaxy_zoo2":"galaxy", "digital_typhoon":"typhoon", "aurora_unlabeled":"aurora", "synthetic_auxiliary":"syn aux", "synthetic":"syn det"}[r["domain"]], r["sampled_unique"], r["image_draws"]] for r in counts]
    table = ax.table(cellText=table_rows, colLabels=["Arm", "Input", "Unique", "Draws"], loc="center", cellLoc="center")
    table.auto_set_font_size(False); table.set_fontsize(6.5); table.scale(1., 1.10)
    fig.subplots_adjust(left=.20, wspace=.70)
    sources = [ROOT / "data/external_manifest.json", ROOT / "data/aurora_manifest.json", ROOT / "data/diagnostic_manifest.json", ROOT / "data/original_inventory.json"] + [sequence(a)[1] for a in ARMS]
    finish(fig, "raw_q1_data_composition", "raw", ["q1", "q2"], counts, sources,
           "Pool sizes differ from sampled unique images and draws. Public 63 are unlabeled convenience inputs.\nEach arm: 1500 detector updates; 1500 image draws per auxiliary stream, sampled with replacement.")
    morphology = load_csv(REVIEW / "figures_train_morphology.csv")
    for split in ("validation", "test_locked"):
        value = read(ROOT / f"results/synthetic_evaluation/{split}/manifest.json")
        for i, meta in enumerate(value["generator_metadata"]):
            morphology.extend(meta_rows(meta, split, f"{split}_{i:05d}"))
    for r in morphology:
        for k in ("visible_turn_degrees", "visible_fraction", "box_area_fraction", "box_width_fraction", "box_height_fraction", "radius_change_fraction"):
            r[k] = float(r[k])
        r["is_target"] = r["is_target"] is True or str(r["is_target"]).lower() == "true"
    fig, axes = chart(1, 2, 3.7)
    for i, split in enumerate(("train", "validation", "test_locked")):
        rows = [r for r in morphology if r["split"] == split and r["is_target"]]
        label = f"{split.replace('_locked','')} ({len(rows)} boxes)"
        ecdf(axes[0, 0], [r["box_area_fraction"] for r in rows], label, COLORS[i], STYLES[i], MARKERS[i])
        axes[0, 1].hist([r["visible_turn_degrees"] for r in rows], bins=np.arange(250, 801, 25), histtype="step", color=COLORS[i], linestyle=STYLES[i], linewidth=1.3, label=label)
    axes[0, 0].set(xlabel="Visible target box area / image area", ylabel="Empirical cumulative fraction", ylim=(0, 1.02))
    axes[0, 1].set(xlabel="Target visible cumulative turn (degrees)", ylabel="Target instances")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.set_size_inches(7.2, 3.9)
    fig.subplots_adjust(top=.76)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53, .85),
               ncol=3, frameon=False, fontsize=7)
    sources = [REVIEW / "figures_train_morphology.csv", REVIEW / "figures_fixed_input_selection.json", ROOT / "code/synthetic.py"] + [ROOT/f"results/synthetic_evaluation/{s}/manifest.json" for s in ("validation", "test_locked")]
    finish(fig, "raw_q1_synthetic_morphology", "raw", ["q1"], morphology, sources,
           "Train: fixed 128 actual detector draws; validation/test: all 256 images each.\nTraining targets log spirals; held-out targets arch spirals. Generator geometry does not define real auroral vortices.")
    appearance = load_csv(REVIEW / "figures_appearance.csv")
    for r in appearance:
        for k in ("mean_luma", "rms_contrast"):
            r[k] = float(r[k])
    fig, axes = chart(1, 2, 3.8)
    for i, domain in enumerate(("synthetic_train", "galaxy_zoo2", "digital_typhoon", "aurora_unlabeled")):
        rows = [r for r in appearance if r["domain"] == domain]
        label = f"{domain.replace('_unlabeled','').replace('_train','')} n={len(rows)}"
        axes[0, 0].scatter([r["mean_luma"] for r in rows], [r["rms_contrast"] for r in rows], s=12, alpha=.65, color=COLORS[i], marker=MARKERS[i], label=label)
        ecdf(axes[0, 1], [r["mean_luma"] for r in rows], label, COLORS[i], STYLES[i])
    axes[0, 0].set(xlabel="Mean luma [0,1]", ylabel="RMS luma contrast [0,1]")
    axes[0, 1].set(xlabel="Mean luma [0,1]", ylabel="Empirical cumulative fraction", ylim=(0, 1.02))
    # Shared category key combines the scatter marker and ECDF linestyle.
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=COLORS[i], marker=MARKERS[i], linestyle=STYLES[i],
                      markersize=4, label=f"{d.replace('_unlabeled','').replace('_train','')} n={sum(r['domain']==d for r in appearance)}")
               for i, d in enumerate(("synthetic_train", "galaxy_zoo2", "digital_typhoon", "aurora_unlabeled"))]
    fig.set_size_inches(7.2, 4.2)
    fig.subplots_adjust(top=.72)
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.53, .81),
               ncol=2, frameon=False, fontsize=7)
    finish(fig, "raw_q2_input_appearance", "raw", ["q1", "q2"], appearance,
           [REVIEW / "figures_appearance.csv", REVIEW / "figures_fixed_input_selection.json", ROOT/"data/external_manifest.json", ROOT/"data/aurora_manifest.json"],
           "RGB resized to 224; luma = 0.2126R + 0.7152G + 0.0722B. Fixed outcome-independent subset.\nAurora: 128 SHA-selected actual unique adaptation inputs. Convenience sampling limits population interpretation.")


def trend(ax, records, key, arm_index, scale=1., auxiliary=False):
    pairs = [(r["step"], float(r[key])*scale) for r in records if r.get(key) is not None]
    if not pairs:
        raise ValueError(f"No logged values for {key}")
    x, y = np.asarray(pairs).T
    ax.plot(x, y, color=COLORS[arm_index], alpha=.12, linewidth=.5)
    blocks = []
    for begin in range(1, 1501, 50):
        mask = (x >= begin) & (x < begin+50)
        if mask.any():
            blocks.append((float(np.median(x[mask])), float(np.median(y[mask]))))
    xx, yy = np.asarray(blocks).T
    ax.plot(xx, yy, color=COLORS[arm_index], linestyle=STYLES[arm_index], marker=MARKERS[arm_index], markevery=5, markersize=3, label=ARMS[arm_index])
    # Setting an upper limit after the first arm disabled autoscaling for later arms.
    # Include every actual step from every arm currently on this axis, plus margin.
    observed_max = max(float(np.max(np.asarray(line.get_ydata(), dtype=float)))
                       for line in ax.lines if len(line.get_ydata()))
    ax.set(xlabel="Optimizer step", xlim=(1, 1500), ylim=(0, max(observed_max*1.08, 1e-12)))


def process_figures(summary):
    histories = {r["arm"]: r["history"] for r in summary["runs"] if r["stage"] == "screen"}
    source = [ROOT / "results/training_summary.json"]
    all_rows = [{"arm": arm, **row} for arm in ARMS for row in histories[arm]]
    fig, axes = chart(1, 3, 3.6)
    for j, (key, scale, label) in enumerate((("center", 1, "Center focal loss"), ("wh", 10, "10 x normalized WH L1"), ("offset", 1, "Offset smooth L1"))):
        for i, arm in enumerate(ARMS):
            trend(axes[0, j], histories[arm], key, i, scale)
        axes[0, j].set_ylabel(label)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.subplots_adjust(top=.76)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53, .85),
               ncol=4, frameon=False, fontsize=7)
    finish(fig, "process_q1_detection_losses", "process", ["q1", "q2"], all_rows, source,
           "All 1500 optimizer steps, seed 2026. Faint: raw steps; thick: fixed nonoverlapping 50-step medians.\nMedians summarize the trajectory; no between-seed uncertainty is estimated.")
    fig, axes = chart(1, 3, 3.6)
    for j, key in enumerate(("curve", "tangent")):
        for i in (1, 3):
            trend(axes[0, j], histories[ARMS[i]], key, i)
        axes[0, j].set_ylabel({"curve":"Balanced curve BCE", "tangent":"Axial direction loss"}[key])
    for i in (1, 3):
        for j, key in enumerate(("curve", "tangent")):
            ecdf(axes[0, 2], [r[key] for r in histories[ARMS[i]] if r["step"] > 1250],
                 f"{ARMS[i]} {key}", COLORS[i], ("-", "--")[j], MARKERS[i])
    axes[0, 2].set(xlabel="Logged geometric loss", ylabel="Tail-step cumulative fraction", ylim=(0, 1.02))
    handles, labels = axes[0, 2].get_legend_handles_labels()
    fig.set_size_inches(7.2, 4.2)
    fig.subplots_adjust(top=.72)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53, .81),
               ncol=2, frameon=False, fontsize=7)
    finish(fig, "process_q1_geometry_losses", "process", ["q1"], [r for r in all_rows if r["arm"].startswith("G1")], source,
           "Only G1 arms have direct geometry supervision; G0 logged zeros indicate that loss is switched off.\nTail distribution: steps 1251-1500, not independent experimental replicates. No saved geometric prediction tensors.")
    fig, axes = chart(1, 3, 3.6)
    for j, key in enumerate(("common_public_reconstruction", "domain_reconstruction")):
        for i, arm in enumerate(ARMS):
            trend(axes[0, j], histories[arm], key, i, auxiliary=True)
        axes[0, j].set_ylabel(("Common public" if j == 0 else "Domain source") + " masked L1")
    for i, arm in enumerate(ARMS):
        tail = [r for r in histories[arm] if r["step"] > 1250 and r.get("domain_reconstruction") is not None]
        axes[0, 2].scatter([i + .14*(j/max(len(tail)-1,1)-.5) for j in range(len(tail))], [r["domain_reconstruction"] for r in tail], marker=MARKERS[i], s=7, color=COLORS[i], alpha=.4)
    axes[0, 2].set(xticks=range(4), xticklabels=ARMS, ylabel="Tail domain masked L1", xlabel="Arm (single seed)", ylim=(0, None))
    axes[0, 0].legend(fontsize=6.5)
    finish(fig, "process_q2_reconstruction_losses", "process", ["q2"], [r for r in all_rows if r.get("domain_reconstruction") is not None], source,
           "Even steps only; odd-step missing auxiliary loss is not replaced by zero. A0: synthetic; A1: unlabeled aurora.\nInput masked before both branches; tail dots are actual updates 1251-1500, not seed uncertainty.")


def evaluation_inputs():
    result = {}
    for arm in ARMS:
        for group in ("validation", "test_locked", "positive", "negative"):
            path = ROOT / f"results/evaluation/{arm}_{group}_t0.3.json"
            value = read(path)
            if float(value["settings"]["score_threshold"]) != .3:
                raise ValueError("Primary-threshold mismatch")
            result[arm, group] = (value, path)
    return result


def result_figures(evals):
    fig, axes = chart(1, 2, 4.0)
    rows = []
    for j, group in enumerate(("validation", "test_locked")):
        ax = axes[0, j]
        for i, arm in enumerate(ARMS):
            agg = evals[arm, group][0]["aggregate"]
            row = dict(arm=arm, group=group, **agg); rows.append(row)
            ax.scatter(np.arange(3)+(i-1.5)*.13, [agg[k] for k in ("precision", "recall", "f1")], color=COLORS[i], marker=MARKERS[i], s=28, label=arm)
        ax.set(xticks=range(3), xticklabels=["Precision", "Recall", "F1"], ylabel="Pooled box metric", ylim=(0, 1.05), title=f"{chr(97+j)}  {group}")
        count_text = "  ".join(f"{r['arm']}: {r['TP']}/{r['FP']}/{r['FN']}" for r in rows if r["group"] == group)
        ax.text(.5, -.18, "TP / FP / FN\n"+count_text.replace("  ", "\n"), transform=ax.transAxes, ha="center", va="top", fontsize=6.2)
    fig.subplots_adjust(bottom=.37)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.subplots_adjust(top=.76)
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.53, .85),
               ncol=4, frameon=False, fontsize=7)
    finish(fig, "result_q1_synthetic_localization", "result", ["q1", "q2"], rows,
           [evals[a, g][1] for a in ARMS for g in ("validation", "test_locked")],
           "Final step1500, seed 2026; 256 images per split. Score >=0.3, NMS 0.3, strict IoU >0.5.\nMetrics pool TP/FP/FN across boxes. One observed value per arm; no error bars or significance claim.")
    fig, axes = chart(1, 3, 4.0)
    rows = []
    for i, arm in enumerate(ARMS):
        positive, negative = evals[arm, "positive"][0], evals[arm, "negative"][0]
        p, n = positive["aggregate"], negative["aggregate"]
        rows.extend([dict(arm=arm, group="positive", **p), dict(arm=arm, group="negative", **n)])
        axes[0, 0].barh(i, p["TP"], color=COLORS[i], edgecolor="#333333", height=.6)
        axes[0, 0].barh(i, p["FN"], left=p["TP"], facecolor="white", edgecolor=COLORS[i], hatch="///", height=.6)
        axes[0, 0].text(46, i, f"{p['TP']} / {p['FN']}", va="center", fontsize=7)
        axes[0, 1].scatter([i], [p["FP"]/39], marker=MARKERS[i], color=COLORS[i], s=24)
        axes[0, 1].scatter([i], [n["false_positives_per_negative_image"]], marker=MARKERS[i], facecolors="none", edgecolors=COLORS[i], s=38)
        counts = Counter(len(r["predictions"]) for r in negative["per_image"])
        for count, num in counts.items():
            axes[0, 2].scatter(i, count, s=8+num*3, marker=MARKERS[i], facecolors="none", edgecolors=COLORS[i])
            axes[0, 2].annotate(str(num), (i, count), xytext=(4, 1), textcoords="offset points", fontsize=6)
    axes[0, 0].set(yticks=range(4), yticklabels=ARMS, xlabel="45 historical GT boxes", xlim=(0, 58))
    axes[0, 0].text(.02, .02, "Solid: TP; hatched: FN", transform=axes[0, 0].transAxes, fontsize=6.5)
    axes[0, 1].set(xticks=range(4), xticklabels=ARMS, ylabel="Predicted unmatched boxes / image", ylim=(0, None))
    axes[0, 1].text(.5, 1.08, "Filled: 39 positive images\nOpen: 40 nonexpert negatives",
                    transform=axes[0, 1].transAxes, ha="center", va="bottom", fontsize=6.3)
    axes[0, 2].set(xticks=range(4), xticklabels=ARMS, ylabel="Predictions per negative image", ylim=(-.5, 10.8))
    axes[0, 2].text(.03, .97, "Label / size = number of images", transform=axes[0, 2].transAxes, va="top", fontsize=6.2)
    for ax in axes[0, 1:]:
        ax.tick_params(axis="x", rotation=35)
    finish(fig, "result_q2_historical_diagnostics", "result", ["q1", "q2"], rows,
           [evals[a, g][1] for a in ARMS for g in ("positive", "negative")],
           "39 images / 45 boxes: historical zero-shot diagnostic, not new-event validation. 40 negatives: nonexpert screening.\nNegative recall/F1 are undefined (null); all predicted boxes are counted for this diagnostic. Fixed threshold 0.3.")
    fig, axes = chart(1, 2, 3.9)
    labels = ["G at A0", "G at A1", "A at G0", "A at G1", "G x A interaction"]
    tick_labels = labels[:-1] + ["G x A\ninteraction"]
    fig.subplots_adjust(left=.18, right=.97, wspace=.80)
    contrasts = []
    for j, group in enumerate(("validation", "test_locked")):
        v = {a: evals[a, group][0]["aggregate"]["f1"] for a in ARMS}
        values = [v["G1A0"]-v["G0A0"], v["G1A1"]-v["G0A1"], v["G0A1"]-v["G0A0"], v["G1A1"]-v["G1A0"], v["G1A1"]-v["G1A0"]-v["G0A1"]+v["G0A0"]]
        axes[0, j].axvline(0, color="#777777", linewidth=.7)
        for i, value in enumerate(values):
            axes[0, j].plot(value*100, i, marker="o" if i < 4 else "D", color="#0072B2" if i < 4 else "#222222")
            axes[0, j].annotate(f"{value*100:+.2f}", (value*100, i),
                                xytext=(-5 if value < 0 else 5, 0), textcoords="offset points",
                                ha="right" if value < 0 else "left", va="center", fontsize=7)
            contrasts.append(dict(group=group, contrast=labels[i], f1_difference=value, f1_percentage_points=value*100))
        axes[0, j].set(yticks=range(5), yticklabels=tick_labels, xlabel="Observed F1 change (pp)", title=f"{chr(97+j)}  {group}")
        axes[0, j].invert_yaxis(); axes[0, j].margins(x=.4, y=.15)
    limits = [ax.get_xlim() for ax in axes.flat]
    common = (min(v[0] for v in limits), max(v[1] for v in limits))
    for ax in axes.flat:
        ax.set_xlim(common)
    finish(fig, "result_q1_factorial_contrasts", "result", ["q1", "q2"], contrasts,
           [evals[a, g][1] for a in ARMS for g in ("validation", "test_locked")],
           "G at A0 = G1A0 - G0A0; G at A1 = G1A1 - G0A1; A analogously.\nInteraction = G1A1 - G1A0 - G0A1 + G0A0. Single seed: observed contrasts, no stability or statistical superiority claim.")


def flow_figure():
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
    fig = plt.figure(figsize=(7.2, 5.8)); ax = fig.add_axes([.02, .14, .96, .74]); ax.set(xlim=(-.06, 1.03), ylim=(-.05, 1.03)); ax.axis("off")
    nodes = [
        ("synthetic", .16, .90, "Synthetic RGB + boxes\nlog -> arch family holdout", "input"),
        ("unlabeled", .74, .90, "Public convenience / aurora\nunlabeled reconstruction", "input"),
        ("mask", .74, .69, "Auxiliary input masking\nbefore both image branches", "process"),
        ("model", .43, .48, "Frozen DINOv2 + detail branch\nshared trainable decoder", "process"),
        ("geometry", .16, .26, "q1: geometry loss G0 / G1\ncurve + axial direction", "process"),
        ("adapt", .74, .26, "q2: domain source A0 / A1\nsynthetic / ordinary aurora", "process"),
        ("eval", .43, .055, "Four paired arms, final step1500\nfixed score0.3, NMS0.3, IoU>0.5", "output")]
    for _, x, y, label, kind in nodes:
        w, h = .37, .12
        if kind == "input":
            patch = Polygon([[x-w/2+.015,y-h/2],[x+w/2,y-h/2],[x+w/2-.015,y+h/2],[x-w/2,y+h/2]], facecolor="#f2f2f2", edgecolor="#444444", linewidth=.8)
        elif kind == "output":
            patch = FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.01",facecolor="#eeeeee",edgecolor="#222222",linewidth=.8)
        else:
            patch = Rectangle((x-w/2,y-h/2),w,h,facecolor="white",edgecolor="#444444",linewidth=.8)
        ax.add_patch(patch); ax.text(x,y,label,ha="center",va="center",fontsize=8)
    edges = [((.16,.84),(.28,.55)), ((.74,.84),(.74,.76)), ((.70,.63),(.58,.54)),
             ((.35,.42),(.20,.33)), ((.56,.42),(.70,.33)), ((.20,.20),(.34,.12)), ((.70,.20),(.52,.12))]
    for start, end in edges:
        ax.add_patch(FancyArrowPatch(start,end,arrowstyle="-|>",mutation_scale=9,linewidth=.8,color="#333333"))
    rows = [dict(id=k, x=x, y=y, label=label, node_kind=kind) for k,x,y,label,kind in nodes]
    finish(fig, "flow_overall_model", "flow", ["q1", "q2"], rows,
           [ROOT/"protocol.json", ROOT/"code/model.py", ROOT/"code/data_io.py", ROOT/"code/run_experiment.py"],
           "Training: synthetic localization and geometry supervision; unlabeled masked reconstruction every two steps.\nEvaluation: synthetic validation/test and historical diagnostics. No new expert real-instance supervision; no intervention tests.")


def case_figures(evals):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    selection_path = REVIEW / "case_selection.json"
    selection = read(selection_path)
    if sha(selection_path) != "b3de73547ac16087651a2fd2b6ef50d72476f2162c1a793c48c2a442acd1576c":
        raise RuntimeError("Prespecified case selection changed")
    for case in selection["cases"]:
        group, identity = case["group"], case["id"]
        cases = []
        for arm in ARMS:
            matches = [r for r in evals[arm, group][0]["per_image"] if r["id"] == identity]
            if len(matches) != 1:
                raise ValueError(f"Missing or duplicate fixed case {arm}/{identity}")
            cases.append(matches[0])
        reference = cases[0]
        path = Path(reference["path"])
        if sha(path) != reference["sha256"]:
            raise RuntimeError("Case input image SHA changed")
        if any((r["sha256"], r["width"], r["height"], r["boxes"]) != (reference["sha256"],reference["width"],reference["height"],reference["boxes"]) for r in cases):
            raise ValueError("Paired case inputs or GT disagree")
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"))
        fig, axes = plt.subplots(1, 5, figsize=(12., 3.6))
        fig.subplots_adjust(left=.015,right=.99,top=.79,bottom=.22,wspace=.08)
        width, height = reference["width"], reference["height"]
        rows, arrays = [], {"source_rgb": array, "gt_xyxy": np.asarray(reference["boxes"] or [], float).reshape(-1,4)}
        for panel, ax in enumerate(axes):
            ax.imshow(array, extent=(0,width,height,0)); ax.set(xlim=(0,width),ylim=(height,0)); ax.set_aspect("equal"); ax.set_xticks([]);ax.set_yticks([])
            name = "Original + GT" if panel == 0 else ARMS[panel-1]
            ax.set_title(name,fontsize=10)
            for k, b in enumerate(reference["boxes"] or []):
                ax.add_patch(Rectangle((b[0],b[1]),b[2]-b[0],b[3]-b[1],fill=False,edgecolor="#56B4E9",linewidth=1.4,linestyle="--"))
                ax.text(b[0], max(0,b[1]-2), f"GT{k+1}", color="white", fontsize=6.5,va="bottom",bbox=dict(facecolor="#0072B2",alpha=.85,pad=.5,edgecolor="none"))
                if panel == 0:
                    rows.append(dict(panel=name, kind="ground_truth", box_index=k, x1=b[0],y1=b[1],x2=b[2],y2=b[3],score=None,image_sha256=reference["sha256"]))
            if panel:
                preds = cases[panel-1]["predictions"]
                arrays[f"{name}_predictions_xyxy_score"] = np.asarray([[p[k] for k in ("x1","y1","x2","y2","score")] for p in preds],float).reshape(-1,5)
                for k,p in enumerate(preds):
                    x1,y1,x2,y2 = [p[v] for v in ("x1","y1","x2","y2")]
                    ax.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="#E69F00",linewidth=1.2,linestyle="-"))
                    # Numeric tag and score are placed inside the upper-left box corner, clipped to native image.
                    ax.text(max(0,min(x1,width-60)),max(0,min(y1,height-14)),f"P{k+1} {p['score']:.2f}",color="black",fontsize=6.2,va="top",bbox=dict(facecolor="#F0E442",alpha=.92,pad=.5,edgecolor="none"))
                    rows.append(dict(panel=name,kind="prediction",box_index=k,**p,image_sha256=reference["sha256"]))
                if not preds:
                    ax.text(.5,.04,"No prediction >=0.30",transform=ax.transAxes,ha="center",color="white",fontsize=6.5,bbox=dict(facecolor="black",alpha=.75,pad=1))
        if not rows:
            rows.append(dict(panel="all",kind="no_boxes",box_index=None,image_sha256=reference["sha256"]))
        negative = group == "negative"
        caption = ("Nonexpert negative group: no expert instance GT; every drawn prediction is a diagnostic count.\n" if negative else "GT: blue dashed; predictions: orange solid with absolute sigmoid scores.\n")
        caption += "Same native coordinates and image scale in all panels. Fixed case chosen before predictions; score >=0.30, top10, NMS0.30."
        finish(fig, f"case_{group}_{identity}", "case", ["q1","q2"], rows,
               [selection_path,path]+[evals[a,group][1] for a in ARMS],caption,arrays)


def render(only=None, ids=None):
    global RENDER_IDS
    RENDER_IDS = set(ids.split(",")) if ids else None
    extension_binding = verify_extension_binding()
    status = read(ROOT/"results/pipeline_status.json")
    if status["status"] != "computations_complete_pending_independent_P2":
        raise RuntimeError("Formal export waits for complete computations and explicit parent-agent notification")
    lock = read(ROOT/"results/screen_model_lock.json")
    summary = read(ROOT/"results/training_summary.json")
    runs = {r["arm"]: r for r in summary["runs"] if r["stage"] == "screen"}
    if set(runs) != set(ARMS) or any(runs[a]["completed_steps"] != 1500 or runs[a]["status"] != "complete" or len(runs[a]["history"]) != 1500 for a in ARMS):
        raise RuntimeError("Incomplete final1500 training summary")
    if any(runs[a]["final_sha256"] != lock["final_checkpoints"][a] for a in ARMS):
        raise RuntimeError("Training SHA does not match final model lock")
    # All inputs are immutable during rendering. Detect accidental concurrent changes.
    inputs = [ROOT/"protocol.json", ROOT/"results/training_summary.json", ROOT/"results/screen_model_lock.json", REVIEW/"case_selection.json"]
    inputs += sorted((ROOT/"results/evaluation").glob("*_t0.3.json"))
    inputs += [sequence(a)[1] for a in ARMS]
    before = {str(p):sha(p) for p in inputs}
    setup()
    evals = evaluation_inputs()
    if only in (None,"raw"): raw_figures()
    if only in (None,"process"): process_figures(summary)
    if only in (None,"result"): result_figures(evals)
    if only in (None,"flow"): flow_figure()
    if only in (None,"case"): case_figures(evals)
    if any(sha(p) != digest for p,digest in before.items()):
        raise RuntimeError("A source changed during rendering")
    verify_extension_binding()
    manifest_path = REVIEW/"figures_manifest.json"
    previous = read(manifest_path)["figures"] if (only or ids) and manifest_path.exists() else []
    replacement_ids = {f["id"] for f in FIGURES}
    figures = [f for f in previous if f["id"] not in replacement_ids] + FIGURES
    write_json(manifest_path, {"schema_version":1,"created_utc":datetime.now(timezone.utc).isoformat(),
        "status":"pending_independent_actual_visual_and_export_audit", "script":file_entry(Path(__file__)),
        "extension_binding":file_entry(extension_binding),
        "locked_inputs":[file_entry(p) for p in inputs], "figures":figures,
        "coverage":{c:{"count":sum(f["category"]==c for f in figures),"questions":sorted({q for f in figures if f["category"]==c for q in f["questions"]})} for c in ("raw","process","result","flow","case")},
        "not_measured":["paired intervention consistency","saved geometric prediction maps","between-seed stability","expert new-event real localization"]})
    print(json.dumps({"rendered":len(FIGURES),"total_logical_figures":len(figures),"manifest":str(manifest_path)},ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare",action="store_true")
    parser.add_argument("--render",action="store_true")
    parser.add_argument("--only",choices=["raw","process","result","flow","case"])
    parser.add_argument("--ids", help="Comma-separated logical figure IDs to update after an independently bound layout repair")
    args = parser.parse_args()
    if args.prepare == args.render:
        parser.error("Choose exactly one of --prepare or --render")
    if args.prepare: prepare()
    else: render(args.only, args.ids)
