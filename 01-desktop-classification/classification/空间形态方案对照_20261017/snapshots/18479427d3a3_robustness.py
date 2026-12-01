"""Frozen-model, paired clean-versus-corruption robustness evaluation.

Perturbations act on resized grayscale intensities [0,1], before normalization.
Real weak-vortex/strong-arc groups use reviewed external annotations with their
source retained. AI scene screening is explicitly exploratory, not expert annotation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from map_evaluation import (
    MAP_ORDER, as_localization_model, case_id, classification_forward, freeze_config, imagefolder_records,
    load_checkpoint_model, load_grayscale, parse_box_file, pixels_to_tensor,
    pooled_metrics, run_localization, sha256_file, write_csv, write_json,
)


def default_conditions():
    """Three noise/blur levels; brightness and contrast each have two directions."""
    values = [{"name": "clean", "family": "clean", "severity": 0, "direction": "none", "value": 0.0}]
    for severity, sigma in enumerate((0.03, 0.06, 0.10), 1):
        values.append({"name": f"noise_{severity}", "family": "noise", "severity": severity,
                       "direction": "additive", "value": sigma})
    for family in ("brightness", "contrast"):
        for direction, factors in (("decrease", (0.8, 0.6, 0.4)), ("increase", (1.2, 1.4, 1.6))):
            for severity, factor in enumerate(factors, 1):
                values.append({"name": f"{family}_{direction}_{severity}", "family": family,
                               "severity": severity, "direction": direction, "value": factor})
    for severity, sigma in enumerate((1.0, 2.0, 3.0), 1):
        values.append({"name": f"blur_{severity}", "family": "blur", "severity": severity,
                       "direction": "gaussian", "value": sigma})
    return values


def perturb_pixels(pixels, condition, record=None, seed=26):
    value = np.asarray(pixels, dtype=np.float32)
    family, amount = condition["family"], float(condition["value"])
    if family == "clean":
        return value.copy()
    if family == "noise":
        record_key = str((record or {}).get("path", (record or {}).get("id", "anonymous")))
        digest = hashlib.sha256(f"{seed}|{condition['name']}|{record_key}".encode("utf-8")).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
        perturbed = value + rng.normal(0.0, amount, value.shape).astype(np.float32)
    elif family == "brightness":
        perturbed = value * amount
    elif family == "contrast":
        center = float(value.mean())
        perturbed = center + amount * (value - center)
    elif family == "blur":
        import cv2
        perturbed = cv2.GaussianBlur(value, (0, 0), sigmaX=amount, sigmaY=amount,
                                    borderType=cv2.BORDER_REFLECT_101)
    else:
        raise ValueError("Unknown perturbation family: " + family)
    return np.clip(perturbed, 0.0, 1.0).astype(np.float32)


def classification_metrics(rows, class_count=2):
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    for row in rows:
        confusion[int(row["label"]), int(row["pred_cls"])] += 1
    scores = []
    for index in range(class_count):
        tp = int(confusion[index, index])
        fp = int(confusion[:, index].sum()) - tp
        fn = int(confusion[index].sum()) - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        scores.append((p, r, 2 * p * r / (p + r) if p + r else 0.0))
    total = len(rows)
    return {"image_count": total, "correct_count": int(confusion.trace()),
            "accuracy": float(confusion.trace()) / total if total else 0.0,
            "macro_precision": float(np.mean([s[0] for s in scores])),
            "macro_recall": float(np.mean([s[1] for s in scores])),
            "macro_f1": float(np.mean([s[2] for s in scores])),
            "confusion_matrix": json.dumps(confusion.tolist()),
            "negative_image_count": int(confusion[0].sum()) if class_count == 2 else None,
            "negative_false_positive_count": int(confusion[0, 1]) if class_count == 2 else None,
            "negative_classifier_fpr": float(confusion[0, 1] / confusion[0].sum()) if class_count == 2 and confusion[0].sum() else None,
            "mean_true_class_probability": float(np.mean([r["true_class_probability"] for r in rows])) if rows else 0.0}


def bootstrap_mean_difference(differences, seed=26, repetitions=2000):
    differences = np.asarray(differences, dtype=np.float64)
    if not len(differences):
        return (None, None)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(differences), (repetitions, len(differences)))
    values = differences[indices].mean(axis=1)
    return tuple(float(v) for v in np.quantile(values, (0.025, 0.975)))


def classification_pairs(clean, corrupted, condition_name, seed=26):
    base = {r["id"]: r for r in clean}
    current = {r["id"]: r for r in corrupted}
    if base.keys() != current.keys() or len(base) != len(clean) or len(current) != len(corrupted):
        raise ValueError("Paired classification IDs differ or are duplicated")
    pairs = []
    for identifier in sorted(base):
        a, b = base[identifier], current[identifier]
        if int(a["label"]) != int(b["label"]):
            raise ValueError("Paired target label differs")
        pairs.append({"id": identifier, "filename": a["filename"], "condition": condition_name,
                      "label": a["label"], "clean_pred": a["pred_cls"], "corrupt_pred": b["pred_cls"],
                      "clean_correct": a["correct"], "corrupt_correct": b["correct"],
                      "correct_difference": b["correct"] - a["correct"],
                      "true_probability_difference": b["true_class_probability"] - a["true_class_probability"],
                      "prediction_changed": int(a["pred_cls"] != b["pred_cls"])})
    n01 = sum(r["clean_correct"] == 0 and r["corrupt_correct"] == 1 for r in pairs)
    n10 = sum(r["clean_correct"] == 1 and r["corrupt_correct"] == 0 for r in pairs)
    try:
        from scipy.stats import binomtest
        p_value = float(binomtest(n01, n01 + n10, p=0.5).pvalue) if n01 + n10 else 1.0
    except ImportError:
        p_value = None
    low, high = bootstrap_mean_difference([r["correct_difference"] for r in pairs], seed)
    summary = {"condition": condition_name, "image_count": len(pairs),
               "accuracy_difference": float(np.mean([r["correct_difference"] for r in pairs])),
               "accuracy_difference_ci_low": low, "accuracy_difference_ci_high": high,
               "probability_difference": float(np.mean([r["true_probability_difference"] for r in pairs])),
               "prediction_change_count": sum(r["prediction_changed"] for r in pairs),
               "clean_wrong_corrupt_right": n01, "clean_right_corrupt_wrong": n10,
               "mcnemar_exact_p": p_value, "ci_unit": "resampled image (paired)",
               "inference_limit": "uncorrected exploratory pairwise comparison; reused train/val split"}
    return pairs, summary


def evaluate_classification(model, records, output_dir, condition, device="cuda", image_size=440,
                            batch_size=4, seed=26, classes=("0", "1"), checkpoint_report=None):
    import torch
    records = list(records)
    output_dir = Path(output_dir)
    freeze_config(output_dir, {"experiment": "frozen classification robustness", "condition": condition,
                              "image_size": image_size, "perturbation_seed": seed, "classes": list(classes),
                              "checkpoint": checkpoint_report or getattr(model, "_supplement_load_report", {}),
                              "inputs": [{"id": case_id(r), "sha256": sha256_file(r["path"]),
                                          "path": str(Path(r["path"]).resolve()), "label": int(r["label"])} for r in records]})
    prediction_path = output_dir / "predictions.json"
    existing = json.loads(prediction_path.read_text(encoding="utf-8")) if prediction_path.exists() else []
    saved = {row["id"]: row for row in existing}
    if len(saved) != len(existing):
        raise ValueError("Duplicate resumed classification IDs")
    pending = [r for r in records if case_id(r) not in saved]
    for start in range(0, len(pending), batch_size):
        group = pending[start:start + batch_size]
        images = [perturb_pixels(load_grayscale(r["path"], image_size)[0], condition, r, seed) for r in group]
        with torch.inference_mode():
            logits = classification_forward(model, pixels_to_tensor(np.stack(images)).to(device))
            probabilities = logits.softmax(dim=1).float().cpu().numpy()
            logits_cpu = logits.float().cpu().numpy()
        for record, probability, logit in zip(group, probabilities, logits_cpu):
            label, pred = int(record["label"]), int(probability.argmax())
            identifier = case_id(record)
            saved[identifier] = {"id": identifier, "filename": record["filename"], "path": record["path"],
                                 "label": label, "pred_cls": pred, "correct": int(label == pred),
                                 "true_class_probability": float(probability[label]),
                                 "probabilities": probability.tolist(), "logits": logit.tolist(),
                                 "condition": condition["name"]}
        write_json(prediction_path, list(saved.values()))
        if start % (batch_size * 25) == 0 or start + batch_size >= len(pending):
            print(f"Classification {condition['name']}: {min(start + batch_size, len(pending))}/{len(pending)}", flush=True)
    rows = [saved[case_id(record)] for record in records]
    csv_rows = [{**r, "probabilities": json.dumps(r["probabilities"]), "logits": json.dumps(r["logits"])} for r in rows]
    write_csv(output_dir / "per_image_classification.csv", csv_rows)
    summary = {"condition": condition["name"], **classification_metrics(rows, len(classes))}
    write_csv(output_dir / "summary.csv", [summary])
    write_json(output_dir / "completion.json", {"status": "complete", "image_count": len(rows), "training_count": 0})
    return rows, summary


def read_localization_rows(output_dir):
    import csv
    with (Path(output_dir) / "per_image_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("tp", "fp", "fn", "gt_count", "prediction_count", "pred_cls", "selected_class"):
            row[key] = int(row[key])
        for key in ("precision", "recall", "f1"):
            row[key] = float(row[key])
    return rows


def localization_pairs(clean_rows, corrupt_rows, condition_name, seed=26, repetitions=2000):
    base = {(r["id"], r["map"]): r for r in clean_rows}
    current = {(r["id"], r["map"]): r for r in corrupt_rows}
    if base.keys() != current.keys():
        raise ValueError("Paired localization IDs differ")
    pairs, summaries = [], []
    for name in MAP_ORDER:
        keys = sorted(k for k in base if k[1] == name)
        a, b = [base[k] for k in keys], [current[k] for k in keys]
        for k in keys:
            pairs.append({"id": k[0], "map": name, "condition": condition_name,
                          "filename": base[k]["filename"],
                          **{f"clean_{field}": base[k][field] for field in ("tp", "fp", "fn", "f1")},
                          **{f"corrupt_{field}": current[k][field] for field in ("tp", "fp", "fn", "f1")},
                          "f1_difference": current[k]["f1"] - base[k]["f1"]})
        clean_metrics, corrupt_metrics = pooled_metrics(a), pooled_metrics(b)
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, len(keys), (repetitions, len(keys)))
        def boot_f1(rows):
            counts = np.asarray([[r["tp"], r["fp"], r["fn"]] for r in rows])
            total = counts[indices].sum(axis=1)
            denominator = 2 * total[:, 0] + total[:, 1] + total[:, 2]
            return np.divide(2 * total[:, 0], denominator, out=np.zeros(repetitions), where=denominator > 0)
        low, high = np.quantile(boot_f1(b) - boot_f1(a), (0.025, 0.975))
        summaries.append({"condition": condition_name, "map": name, "image_count": len(keys),
                          **{f"clean_{key}": clean_metrics[key] for key in ("precision", "recall", "f1")},
                          **{f"corrupt_{key}": corrupt_metrics[key] for key in ("precision", "recall", "f1")},
                          "pooled_f1_difference": corrupt_metrics["f1"] - clean_metrics["f1"],
                          "f1_difference_ci_low": float(low), "f1_difference_ci_high": float(high),
                          "ci_unit": "paired resampled images; each retains all its boxes",
                          "inference_limit": "39-image exploratory subset; no event grouping correction"})
    return pairs, summaries


def reviewed_difficulty_groups(manifest_path, records_by_split, output_dir):
    """Accept reviewed labels with provenance; generate a blank template if absent.

    CSV fields: id,split,weak_vortex,strong_arc_background,reviewed,reviewer,notes.
    IDs are the full resolved-path SHA IDs used throughout the result files.
    reviewed must be 1 and group labels must be 0 or 1; blanks are unreviewed.
    """
    import csv
    output_dir = Path(output_dir)
    template = [{"id": case_id(record), "split": split, "filename": record["filename"],
                 "path": record["path"], "weak_vortex": "", "strong_arc_background": "",
                 "reviewed": "", "reviewer": "", "notes": ""}
                for split, records in records_by_split.items() for record in records]
    write_csv(output_dir / "difficulty_manifest_template.csv", template)
    if manifest_path is None or not Path(manifest_path).exists():
        status = {"status": "missing_reviewed_manifest", "weak_vortex": "not evaluated",
                  "strong_arc_background": "not evaluated", "reason": "No reviewed scene-label manifest available",
                  "template": str((output_dir / "difficulty_manifest_template.csv").resolve())}
        write_json(output_dir / "difficulty_status.json", status)
        return {}
    with Path(manifest_path).open(encoding="utf-8-sig", newline="") as handle:
        annotations = list(csv.DictReader(handle))
    allowed = {(r["id"], r["split"]) for r in template}
    seen, groups = set(), {}
    for row in annotations:
        key = (row["id"], row["split"])
        if key not in allowed or key in seen:
            raise ValueError("Unknown/duplicate difficulty manifest key: " + str(key))
        seen.add(key)
        if str(row.get("reviewed", "")).strip() != "1":
            continue
        if not str(row.get("reviewer", "")).strip():
            raise ValueError("Reviewed difficulty labels require a reviewer name")
        for name in ("weak_vortex", "strong_arc_background"):
            label = str(row.get(name, "")).strip()
            if label not in {"0", "1", ""}:
                raise ValueError("Difficulty labels must be 0/1/blank")
            if label == "1":
                groups.setdefault((row["split"], name), set()).add(row["id"])
    reviewers = sorted({str(row.get("reviewer", "")).strip() for row in annotations
                        if str(row.get("reviewed", "")).strip() == "1"})
    has_ai = any("AI" in reviewer or "ai_" in reviewer.lower() for reviewer in reviewers)
    source_type = ("AI visual screening, exploratory, not expert annotation" if has_ai
                   else "reviewed external scene labels; reviewer identities retained, expertise not independently verified")
    write_json(output_dir / "difficulty_status.json", {"status": "reviewed_manifest_loaded",
               "source": str(Path(manifest_path).resolve()), "sha256": sha256_file(manifest_path),
               "source_type": source_type, "reviewers": reviewers,
               "counts": {f"{split}/{name}": len(ids) for (split, name), ids in groups.items()}})
    return groups


def run_robustness(model, classification_records, localization_records, output_dir, device="cuda",
                   classes=("0", "1"), image_size=440, batch_size=4, loc_batch_size=1,
                   conditions=None, seed=26, checkpoint_report=None, difficulty_manifest=None,
                   target_class=1):
    output_dir = Path(output_dir)
    conditions = list(conditions or default_conditions())
    if not conditions or conditions[0]["name"] != "clean" or len({c["name"] for c in conditions}) != len(conditions):
        raise ValueError("Unique conditions must start with clean")
    classification_records, localization_records = list(classification_records), list(localization_records)
    output_dir.mkdir(parents=True, exist_ok=True)
    localization_model = model
    localization_report = checkpoint_report
    if localization_records:
        sample_pixels = load_grayscale(localization_records[0]["path"], image_size)[0]
        localization_model = as_localization_model(model, device=device,
                                                   sample_tensor=pixels_to_tensor(sample_pixels).to(device))
        localization_report = getattr(localization_model, "_supplement_load_report", checkpoint_report)
    freeze_config(output_dir, {"experiment": "paired frozen-model robustness",
                              "conditions": conditions, "seed": seed, "image_size": image_size,
                              "classes": list(classes), "target_class": int(target_class),
                              "checkpoint": checkpoint_report or getattr(model, "_supplement_load_report", {}),
                              "classification_ids": [case_id(r) for r in classification_records],
                              "localization_ids": [case_id(r) for r in localization_records]})
    write_json(output_dir / "perturbation_protocol.json", {
        "conditions": conditions, "scale": "resized grayscale [0,1], before (x-.5)/.5 normalization",
        "noise": "zero-mean independent Gaussian, sigma in [0,1], clipped; stable per-image condition seed",
        "brightness": "multiply intensity by factor, then clip",
        "contrast": "image mean + factor*(intensity-image mean), then clip",
        "blur": "OpenCV Gaussian sigma in resized pixels; reflect101 border", "seed": seed,
        "training_count": 0, "threshold": 0.2, "iou_threshold": 0.5, "matching_condition": ">",
        "target_class": target_class, "class_strategy": "fixed vortex class",
        "pairing": "identical image IDs and GT across clean and perturbed conditions",
        "confidence_intervals": "2000 paired image bootstrap, descriptive; no event-level independence assumption",
    })
    classification_summary, localization_summary = [], []
    paired_class_summary, paired_loc_summary, class_pairs, loc_pairs = [], [], [], []
    clean_class, clean_loc = None, None
    for condition in conditions:
        name = condition["name"]
        if classification_records:
            cls_rows, cls_summary = evaluate_classification(model, classification_records,
                output_dir / "classification" / name, condition, device, image_size, batch_size,
                seed, classes, checkpoint_report)
            classification_summary.append({**condition, **cls_summary})
            if name == "clean":
                clean_class = cls_rows
            else:
                pairs, summary = classification_pairs(clean_class, cls_rows, name, seed)
                class_pairs.extend(pairs)
                paired_class_summary.append(summary)
        if localization_records:
            loc_path = output_dir / "localization" / name
            perturbation = lambda image, record, condition=condition: perturb_pixels(image, condition, record, seed)
            summary = run_localization(localization_model, localization_records, loc_path, device, image_size,
                "fixed", target_class, localization_report, perturbation, name, batch_size=loc_batch_size,
                perturbation_spec={"condition": condition, "seed": seed})
            localization_summary.extend([{**condition, **row} for row in summary])
            loc_rows = read_localization_rows(loc_path)
            if name == "clean":
                clean_loc = loc_rows
            else:
                pairs, summary = localization_pairs(clean_loc, loc_rows, name, seed)
                loc_pairs.extend(pairs)
                paired_loc_summary.extend(summary)
    write_csv(output_dir / "classification_summary.csv", classification_summary)
    write_csv(output_dir / "localization_summary.csv", localization_summary)
    write_csv(output_dir / "paired_classification_summary.csv", paired_class_summary)
    write_csv(output_dir / "paired_localization_summary.csv", paired_loc_summary)
    write_csv(output_dir / "paired_classification_per_image.csv", class_pairs)
    write_csv(output_dir / "paired_localization_per_image.csv", loc_pairs)
    groups = reviewed_difficulty_groups(difficulty_manifest,
        {"classification": classification_records, "localization": localization_records}, output_dir)
    difficulty_status = json.loads((output_dir / "difficulty_status.json").read_text(encoding="utf-8"))
    group_rows = []
    for (split, name), ids in groups.items():
        if split == "classification":
            selected = [r for r in clean_class if r["id"] in ids]
            group_rows.append({"split": split, "group": name, "map": "classification",
                               "source_type": difficulty_status.get("source_type"),
                               "reviewers": json.dumps(difficulty_status.get("reviewers", [])),
                               "metrics": json.dumps(classification_metrics(selected, len(classes)), ensure_ascii=False)})
        else:
            for map_name in MAP_ORDER:
                selected = [r for r in clean_loc if r["id"] in ids and r["map"] == map_name]
                group_rows.append({"split": split, "group": name, "map": map_name,
                                   "source_type": difficulty_status.get("source_type"),
                                   "reviewers": json.dumps(difficulty_status.get("reviewers", [])),
                                   "metrics": json.dumps(pooled_metrics(selected), ensure_ascii=False)})
    write_csv(output_dir / "reviewed_difficulty_group_metrics.csv", group_rows)
    write_json(output_dir / "completion.json", {"status": "synthetic_robustness_complete",
               "condition_count": len(conditions), "classification_image_count": len(classification_records),
               "localization_image_count": len(localization_records), "training_count": 0,
               "real_difficulty_groups": "evaluated" if groups else "missing reviewed annotations",
               "difficulty_source_type": difficulty_status.get("source_type"),
               "difficulty_reviewers": difficulty_status.get("reviewers", [])})
    return {"classification": classification_summary, "localization": localization_summary,
            "paired_classification": paired_class_summary, "paired_localization": paired_loc_summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--val-root")
    parser.add_argument("--loc-root")
    parser.add_argument("--boxes")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--difficulty-manifest")
    args = parser.parse_args()
    model, classes, report = load_checkpoint_model(args.project_root, args.checkpoint, args.device)
    class_records = imagefolder_records(args.val_root, classes) if args.val_root else []
    loc_records = parse_box_file(args.boxes, args.loc_root) if args.boxes and args.loc_root else []
    run_robustness(model, class_records, loc_records, args.output, args.device, classes,
                   batch_size=args.batch_size, checkpoint_report=report, difficulty_manifest=args.difficulty_manifest)


if __name__ == "__main__":
    main()
