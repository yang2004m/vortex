"""Frozen checkpoint map ablations and localization diagnostics.

The original p2 eval output is SAF-only. Four maps are reconstructed from one
forward_features call, never by treating model(x)[1] as a PPCAM heatmap.
Torch is imported lazily, so importing this module does not initialize CUDA.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

MAP_ORDER = ("M0_SAF_only", "M1_SA_x_SAF", "M2_PSA_only", "M3_PSA_x_SAF")
HEATMAP_THRESHOLDS = tuple(round(i * 0.05, 2) for i in range(1, 11))
IOU_THRESHOLDS = tuple(round(i * 0.1, 1) for i in range(1, 10))
PROTOCOL = {
    "normalization": "per-image per-map minmax after bilinear resize",
    "heatmap_threshold": 0.2, "heatmap_condition": ">=", "connectivity": 8,
    "minimum_component_area": 1, "iou_threshold": 0.5, "iou_condition": ">",
    "boxes": "continuous [x1,y1,x2-exclusive,y2-exclusive]; no +1",
    "matching": "max-cardinality, then max-total-IoU, then deterministic tie",
    "default_class_strategy": "fixed vortex class index 1; no per-image GT class selection",
    "classifier_gate": "primary map metrics ungated; gated counts separately require predicted vortex class",
    "sensitivity": "diagnostic grid; no test-set threshold selection",
}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows, fieldnames=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fieldnames = fieldnames or (list(rows[0]) if rows else [])
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def import_source(path, name):
    import sys
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    module = importlib.util.module_from_spec(spec)
    # timm.register_model resolves the defining module through sys.modules.
    # Register before execution, just as Python's normal importer does.
    previous = sys.modules.get(name)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
        raise
    return module


def load_checkpoint_model(project_root, checkpoint, device="cuda", model_factory=None,
                          state_dict_key="model", classes=None, for_localization=False):
    """Strict loading; model_factory permits independent structural wrappers.

    model_factory is a no-argument callable. Prefix changes / partial loads are
    deliberately not automatic: the supplied factory must match checkpoint keys.
    """
    import torch
    project_root = Path(project_root)
    source = project_root / "codex/paper_experiment_codes/01_PPCAM分类训练/model.py"
    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    variant = payload.get("variant") if isinstance(payload, dict) else None
    if for_localization and variant and variant != "spatial_channel":
        raise ValueError("Four-map localization is supported only for serial spatial_channel checkpoints")
    if model_factory is None and variant and not for_localization:
        from backbone_variants import build_variant
        variant = payload["variant"]
        model_factory = lambda: build_variant(variant, seed=int(payload.get("seed", 26)))
        source = Path(__file__).resolve().parent / "backbone_variants.py"
    if model_factory is None:
        module = import_source(source, "supplement_original_ppcam")
        model_factory = lambda: module.deit_p2_base_patch16_224(pretrained=False, num_classes=2)
    model = model_factory()
    if state_dict_key is None:
        state = payload
    else:
        if not isinstance(payload, dict) or state_dict_key not in payload:
            raise ValueError("Checkpoint missing state_dict key " + str(state_dict_key))
        state = payload[state_dict_key]
    model.load_state_dict(state, strict=True)
    checkpoint_classes = payload.get("classes") if isinstance(payload, dict) else None
    classes = [str(c) for c in (classes or checkpoint_classes or [])]
    if not classes:
        raise ValueError("Checkpoint classes absent: supply an explicitly audited class order")
    if len(classes) != model.num_classes:
        raise ValueError("Class order does not match model.num_classes")
    model = model.to(device).eval()
    report = {"checkpoint": str(Path(checkpoint).resolve()),
              "checkpoint_sha256": sha256_file(checkpoint), "strict": True,
              "model_type": type(model).__name__, "classes": classes,
              "source": str(source.resolve()) if source.exists() else None,
              "source_sha256": sha256_file(source) if source.exists() else None,
              "state_key": state_dict_key, "state_key_count": len(state),
              "checkpoint_variant": variant, "localization_source_factory": for_localization}
    model._supplement_load_report = report
    return model, classes, report


def as_localization_model(model, project_root=None, device=None, sample_tensor=None):
    """Rebuild serial wrapper weights in the strictly compatible original p2.

    Structural alternatives deliberately have no reconstructed PSA protocol.
    Optional sample_tensor verifies identical classification logits before the
    returned model is used for localization; no partial loading is permitted.
    """
    import torch
    variant = getattr(model, "variant", None)
    if variant is None:
        return model
    if variant != "spatial_channel":
        raise ValueError("Only spatial_channel wrapper has source-compatible localization weights")
    project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    source = project_root / "codex/paper_experiment_codes/01_PPCAM分类训练/model.py"
    module = import_source(source, "supplement_localization_serial_source")
    target = module.deit_p2_base_patch16_224(pretrained=False, num_classes=model.num_classes)
    target.load_state_dict(model.state_dict(), strict=True)
    device = device or next(model.parameters()).device
    target = target.to(device).eval()
    model.eval()
    if sample_tensor is not None:
        with torch.inference_mode():
            torch.testing.assert_close(classification_forward(model, sample_tensor),
                                       classification_forward(target, sample_tensor), rtol=1e-5, atol=1e-5)
    report = dict(getattr(model, "_supplement_load_report", {}))
    report.update({"localization_source_factory": True, "converted_from_variant": variant,
                   "conversion_strict": True, "classification_equivalence_checked": sample_tensor is not None,
                   "localization_source": str(source.resolve()), "localization_source_sha256": sha256_file(source)})
    target._supplement_load_report = report
    return target


def parse_box_file(path, image_root):
    records, seen = [], set()
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if fields[0] in seen or (len(fields) - 1) % 4:
            raise ValueError("Invalid/duplicate box record at line " + str(line_number))
        boxes = [list(map(float, fields[i:i + 4])) for i in range(1, len(fields), 4)]
        if any(b[2] <= b[0] or b[3] <= b[1] for b in boxes):
            raise ValueError("Nonpositive GT box extent")
        records.append({"filename": fields[0], "path": str(Path(image_root) / fields[0]),
                        "boxes": boxes, "line_number": line_number})
        seen.add(fields[0])
    return records


def imagefolder_records(root, classes):
    root = Path(root)
    folder_classes = sorted(p.name for p in root.iterdir() if p.is_dir())
    if folder_classes != list(classes):
        raise ValueError("ImageFolder class order differs from the audited checkpoint order")
    extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return [{"filename": p.name, "path": str(p.resolve()), "label": idx,
             "class_name": name, "id": p.relative_to(root).as_posix()}
            for idx, name in enumerate(classes)
            for p in sorted((root / name).rglob("*")) if p.suffix.lower() in extensions]


def load_grayscale(path, image_size=440):
    with Image.open(path) as source:
        original_size = list(source.size)
        image = source.convert("L").resize((image_size, image_size), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255.0
    return pixels, original_size


def pixels_to_tensor(pixels):
    import torch
    value = np.asarray(pixels, dtype=np.float32)
    if value.ndim == 2:
        value = value[None]
    if value.ndim != 3 or not np.isfinite(value).all():
        raise ValueError("Pixels must be finite [H,W] or [B,H,W]")
    return torch.from_numpy(np.ascontiguousarray((value - 0.5) / 0.5)).unsqueeze(1)


def classification_forward(model, tensor):
    """Eval logits with dropout disabled and no eval-only PSA reconstruction.

    Source Block2 branches on its own training flag to calculate PSA. This
    routine changes only that flag temporarily; every child Dropout/DropPath
    remains in eval mode. New wrappers may expose forward_logits instead.
    """
    import torch
    if model.training:
        raise ValueError("Classification requires eval mode")
    if hasattr(model, "forward_logits"):
        return model.forward_logits(tensor)
    required = ("patch_embed", "cls_token", "pos_embed", "pos_drop", "blocks", "norm", "head", "avgpool")
    if not all(hasattr(model, name) for name in required):
        output = model(tensor)
        return output[0] if isinstance(output, (tuple, list)) else output
    batch = tensor.shape[0]
    value = model.patch_embed(tensor)
    value = torch.cat((model.cls_token.expand(batch, -1, -1), value), dim=1)
    value = model.pos_drop(value + model.pos_embed)
    for block in model.blocks:
        original_training = block.training
        try:
            block.training = True
            output = block(value)
            value = output[0] if isinstance(output, (tuple, list)) else output
        finally:
            block.training = original_training
    value = model.norm(value)[:, 1:]
    side = math.isqrt(value.shape[1])
    if side * side != value.shape[1]:
        raise ValueError("Expected square patch grid")
    value = value.reshape(batch, side, side, value.shape[-1]).permute(0, 3, 1, 2).contiguous()
    return model.avgpool(model.head(value)).flatten(1)


def extract_maps(model, tensor, class_strategy="fixed", target_class=1):
    """Single features forward. All results stay on the input device.

    Fixed target_class=1 is the declared vortex class, including when the
    classifier predicts non-vortex. Predicted-class maps are a separate
    diagnostic protocol and must not be mixed into fixed-target metrics.
    """
    import torch
    import torch.nn.functional as functional
    if model.training:
        raise ValueError("Map extraction requires eval mode")
    if class_strategy not in {"fixed", "predicted"}:
        raise ValueError("Class strategy must be fixed or predicted")
    captured, handles = {}, []
    for index, block in enumerate(model.blocks):
        def hook(_module, _inputs, output, index=index):
            if not isinstance(output, (tuple, list)) or len(output) < 2:
                raise ValueError("Spatial attention module did not return raw attention")
            weights = output[1]
            if weights.ndim != 4:
                raise ValueError("Raw SA must be [B,heads,tokens,tokens]")
            captured[index] = weights.mean(dim=1)[:, 0, 1:]
        handles.append(block.attn.register_forward_hook(hook))
    try:
        _cls, patches, psa_layers = model.forward_features(tensor)
    finally:
        for handle in handles:
            handle.remove()
    if len(captured) != len(model.blocks) or len(psa_layers) != len(model.blocks):
        raise ValueError("Missing SA/PSA layers; this model does not support four-map ablation")
    batch, patch_count, channels = patches.shape
    side = math.isqrt(patch_count)
    if side * side != patch_count:
        raise ValueError("Patch grid is not square")
    patch_grid = patches.reshape(batch, side, side, channels).permute(0, 3, 1, 2).contiguous()
    saf_all = model.head(patch_grid)
    logits = model.avgpool(saf_all).flatten(1)
    pred = logits.argmax(dim=1)
    selected_class = pred if class_strategy == "predicted" else torch.full_like(pred, int(target_class))
    if bool(((selected_class < 0) | (selected_class >= model.num_classes)).any()):
        raise ValueError("Invalid target class")
    saf = saf_all.gather(1, selected_class[:, None, None, None].expand(-1, 1, side, side))
    sa = torch.stack([captured[i] for i in range(len(model.blocks))]).sum(0).reshape(batch, 1, side, side)
    psa = torch.stack([layer.mean(1)[:, 0, 1:] for layer in psa_layers]).sum(0).reshape(batch, 1, side, side)
    maps = dict(zip(MAP_ORDER, (torch.relu(saf), torch.relu(sa * saf), torch.relu(psa), torch.relu(psa * saf))))
    maps_resized = {name: functional.interpolate(value, size=tensor.shape[-2:], mode="bilinear", align_corners=False)
                    for name, value in maps.items()}
    return {"logits": logits, "pred_cls": pred, "selected_class": selected_class,
            "saf_all": saf_all, "sa": sa, "psa": psa, "maps_native": maps, "maps": maps_resized}


def load_protocol(project_root=None):
    project_root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    source = project_root / "codex/experiments/pilot_39/code/localization_protocol.py"
    # Its runtime_bootstrap import is only a DLL setup helper, with no torch.
    import sys
    source_dir = str(source.parent)
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    return import_source(source, "supplement_legacy_localization_protocol")


def minmax_normalize(value):
    value = np.asarray(value, dtype=np.float32)
    if value.ndim != 2 or not np.isfinite(value).all():
        raise ValueError("Map must be finite and two-dimensional")
    low, high = float(value.min()), float(value.max())
    return np.zeros_like(value) if high <= low else (value - low) / (high - low)


def component_boxes(value, threshold=0.2):
    import cv2
    binary = (np.asarray(value) >= float(threshold)).astype(np.uint8)
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    predictions = []
    for component in range(1, count):
        x, y, width, height, area = [int(v) for v in stats[component]]
        predictions.append({"component_id": component, "component_area_pixels": area,
                            "box": [float(x), float(y), float(x + width), float(y + height)]})
    return sorted(predictions, key=lambda p: tuple(p["box"]) + (p["component_id"],))


def scale_boxes(boxes, source_size, target_size):
    sx, sy = float(target_size[0]) / source_size[0], float(target_size[1]) / source_size[1]
    return [[b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for b in boxes]


def evaluate_map(value, boxes, heatmap_threshold=0.2, iou_threshold=0.5, protocol=None):
    protocol = protocol or load_protocol()
    predictions = component_boxes(value, heatmap_threshold)
    matches = protocol.deterministic_match(predictions, boxes, iou_threshold)
    metrics = protocol.metrics_from_matches(len(predictions), len(boxes), matches)
    return {"prediction_count": len(predictions), "gt_count": len(boxes), **metrics,
            "predictions": predictions, "matches": matches}


def pooled_metrics(rows):
    total = {key: sum(int(r[key]) for r in rows) for key in ("tp", "fp", "fn", "gt_count", "prediction_count")}
    p = total["tp"] / (total["tp"] + total["fp"]) if total["tp"] + total["fp"] else 0.0
    r = total["tp"] / (total["tp"] + total["fn"]) if total["tp"] + total["fn"] else 0.0
    return {"image_count": len(rows), **total, "precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0}


def case_id(record):
    return hashlib.sha256(str(Path(record["path"]).resolve()).encode("utf-8")).hexdigest()[:16]


def freeze_config(output_dir, config):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Compare the same JSON representation on first run and on resume (tuples
    # such as coordinate sizes become lists on disk).
    config = json.loads(json.dumps(config, ensure_ascii=False))
    config_path = output_dir / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text(encoding="utf-8"))
        if existing != config:
            raise ValueError("Resume configuration differs; use a new output directory")
    else:
        write_json(config_path, config)


def run_localization(model, records, output_dir, device="cuda", image_size=440,
                     class_strategy="fixed", target_class=1, checkpoint_report=None,
                     perturbation=None, condition="clean", heatmap_threshold=0.2,
                     iou_threshold=0.5, batch_size=1, resume=True, perturbation_spec=None):
    import torch
    output_dir = Path(output_dir)
    records = list(records)
    input_manifest = [{"id": case_id(r), "path": str(Path(r["path"]).resolve()),
                       "sha256": sha256_file(r["path"]), "boxes": r.get("boxes", []),
                       "box_coordinate_size": r.get("box_coordinate_size")} for r in records]
    freeze_config(output_dir, {"experiment": "frozen-checkpoint four-map localization",
                              "checkpoint": checkpoint_report or getattr(model, "_supplement_load_report", {}),
                              "class_strategy": class_strategy, "target_class": int(target_class),
                              "image_size": image_size, "condition": condition,
                              "perturbation_spec": perturbation_spec,
                              "heatmap_threshold": heatmap_threshold, "iou_threshold": iou_threshold,
                              "input_manifest": input_manifest, "protocol": PROTOCOL})
    cache_dir = output_dir / "cache"
    cache_dir.mkdir(exist_ok=True)
    pending = [r for r in records if not (resume and (cache_dir / (case_id(r) + ".json")).exists()
                                         and (cache_dir / (case_id(r) + ".npz")).exists())]
    for start in range(0, len(pending), batch_size):
        group = pending[start:start + batch_size]
        pixels, original_sizes = [], []
        for record in group:
            value, original = load_grayscale(record["path"], image_size)
            if perturbation is not None:
                value = perturbation(value, record)
            pixels.append(value)
            original_sizes.append(original)
        tensor = pixels_to_tensor(np.stack(pixels)).to(device)
        with torch.inference_mode():
            result = extract_maps(model, tensor, class_strategy, target_class)
        logits = result["logits"].float().cpu().numpy()
        arrays = {name: value[:, 0].float().cpu().numpy() for name, value in result["maps"].items()}
        for index, (record, original) in enumerate(zip(group, original_sizes)):
            identifier = case_id(record)
            normalized = {name: minmax_normalize(value[index]) for name, value in arrays.items()}
            npz = cache_dir / (identifier + ".npz")
            temporary = npz.with_suffix(".tmp.npz")
            np.savez_compressed(temporary, **normalized)
            temporary.replace(npz)
            boxes = scale_boxes(record.get("boxes", []), record.get("box_coordinate_size") or original,
                                (image_size, image_size))
            write_json(cache_dir / (identifier + ".json"),
                       {"id": identifier, "filename": record["filename"], "path": record["path"],
                        "original_size": original, "evaluation_size": [image_size, image_size],
                        "gt_boxes": boxes, "logits": logits[index].tolist(),
                        "pred_cls": int(np.argmax(logits[index])),
                        "selected_class": int(result["selected_class"][index].item()), "condition": condition})
        print(f"Localization {condition}: {min(start + batch_size, len(pending))}/{len(pending)} pending images", flush=True)
    return summarize_cache(output_dir, heatmap_threshold, iou_threshold)


def cache_records(cache_dir):
    for meta_path in sorted(Path(cache_dir).glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        npz_path = meta_path.with_suffix(".npz")
        if not npz_path.exists():
            raise FileNotFoundError(npz_path)
        with np.load(npz_path, allow_pickle=False) as payload:
            yield meta, {name: payload[name].copy() for name in MAP_ORDER}


def summarize_cache(output_dir, heatmap_threshold=0.2, iou_threshold=0.5):
    output_dir = Path(output_dir)
    protocol = load_protocol()
    config = json.loads((output_dir / "config.json").read_text(encoding="utf-8"))
    target_class = int(config["target_class"])
    rows, details = [], []
    for meta, maps in cache_records(output_dir / "cache"):
        for name, value in maps.items():
            result = evaluate_map(value, meta["gt_boxes"], heatmap_threshold, iou_threshold, protocol)
            gate = int(meta["pred_cls"] == target_class)
            gated_tp = int(result["tp"]) * gate
            gated_fp = int(result["fp"]) * gate
            gated_fn = int(result["gt_count"]) - gated_tp
            details.append({"id": meta["id"], "filename": meta["filename"], "map": name, **result})
            rows.append({"id": meta["id"], "filename": meta["filename"], "map": name,
                         "pred_cls": meta["pred_cls"], "selected_class": meta["selected_class"],
                         "is_negative_image": int(not meta["gt_boxes"]),
                         "classified_as_target": gate, "classifier_gated_tp": gated_tp,
                         "classifier_gated_fp": gated_fp, "classifier_gated_fn": gated_fn,
                         "classifier_gated_prediction_count": int(result["prediction_count"]) * gate,
                         "heatmap_threshold": heatmap_threshold, "iou_threshold": iou_threshold,
                         **{k: v for k, v in result.items() if k not in {"predictions", "matches"}}})
    summary = []
    for name in MAP_ORDER:
        selected = [r for r in rows if r["map"] == name]
        negative = [r for r in selected if r["is_negative_image"]]
        gated = [{"tp": r["classifier_gated_tp"], "fp": r["classifier_gated_fp"],
                  "fn": r["classifier_gated_fn"], "gt_count": r["gt_count"],
                  "prediction_count": r["classifier_gated_prediction_count"]} for r in selected]
        gated_metrics = pooled_metrics(gated)
        summary.append({"map": name, "heatmap_threshold": heatmap_threshold, "iou_threshold": iou_threshold,
                        **pooled_metrics(selected),
                        **{"classifier_gated_" + key: gated_metrics[key] for key in ("tp", "fp", "fn", "precision", "recall", "f1")},
                        "negative_image_count": len(negative),
                        "negative_image_with_predictions": sum(r["prediction_count"] > 0 for r in negative),
                        "negative_map_false_positive_rate": sum(r["prediction_count"] > 0 for r in negative) / len(negative) if negative else None,
                        "mean_fp_per_negative_image": sum(r["fp"] for r in negative) / len(negative) if negative else None,
                        "negative_classifier_fpr": sum(r["classified_as_target"] for r in negative) / len(negative) if negative else None,
                        "negative_gated_map_false_positive_rate": sum(r["classifier_gated_fp"] > 0 for r in negative) / len(negative) if negative else None})
    write_csv(output_dir / "per_image_metrics.csv", rows)
    write_csv(output_dir / "summary_metrics.csv", summary)
    write_json(output_dir / "matching_details.json", details)
    write_json(output_dir / "completion.json", {"status": "complete", "image_count": len(rows) // len(MAP_ORDER),
                                               "training_count": 0, "protocol": PROTOCOL})
    return summary


def run_threshold_scan(cache_dir, output_dir, heatmap_thresholds=HEATMAP_THRESHOLDS,
                       iou_thresholds=IOU_THRESHOLDS):
    output_dir = Path(output_dir)
    protocol = load_protocol()
    summary, per_image = [], []
    all_cases = list(cache_records(cache_dir))
    freeze_config(output_dir, {"experiment": "diagnostic threshold and IoU grid, no model retraining",
                              "cache_dir": str(Path(cache_dir).resolve()), "heatmap_thresholds": list(heatmap_thresholds),
                              "iou_thresholds": list(iou_thresholds), "protocol": PROTOCOL})
    for heat_threshold in heatmap_thresholds:
        for iou_threshold in iou_thresholds:
            rows = []
            for meta, maps in all_cases:
                for name, value in maps.items():
                    predictions = component_boxes(value, heat_threshold)
                    matches = protocol.deterministic_match(predictions, meta["gt_boxes"], iou_threshold)
                    metrics = protocol.metrics_from_matches(len(predictions), len(meta["gt_boxes"]), matches)
                    rows.append({"id": meta["id"], "filename": meta["filename"], "map": name,
                                 "heatmap_threshold": heat_threshold, "iou_threshold": iou_threshold,
                                 "gt_count": len(meta["gt_boxes"]), "prediction_count": len(predictions), **metrics})
            for name in MAP_ORDER:
                summary.append({"map": name, "heatmap_threshold": heat_threshold,
                                "iou_threshold": iou_threshold, "analysis_type": "diagnostic",
                                **pooled_metrics([r for r in rows if r["map"] == name])})
            per_image.extend(rows)
    write_csv(output_dir / "threshold_grid.csv", summary)
    write_csv(output_dir / "threshold_grid_per_image.csv", per_image)
    write_json(output_dir / "completion.json", {"status": "complete", "heatmap_points": len(heatmap_thresholds),
                                               "iou_points": len(iou_thresholds), "training_count": 0,
                                               "no_selected_test_threshold": True})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--checkpoint")
    parser.add_argument("--image-root")
    parser.add_argument("--boxes")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--class-strategy", choices=("fixed", "predicted"), default="fixed")
    parser.add_argument("--target-class", type=int, default=1)
    parser.add_argument("--cache-dir", help="Run a threshold scan instead of a model forward")
    args = parser.parse_args()
    if args.cache_dir:
        run_threshold_scan(args.cache_dir, args.output)
    else:
        if not all((args.checkpoint, args.image_root, args.boxes)):
            parser.error("--checkpoint, --image-root and --boxes are required for inference")
        model, _classes, report = load_checkpoint_model(args.project_root, args.checkpoint, args.device, for_localization=True)
        run_localization(model, parse_box_file(args.boxes, args.image_root), args.output, args.device,
                         class_strategy=args.class_strategy, target_class=args.target_class, checkpoint_report=report)


if __name__ == "__main__":
    main()
