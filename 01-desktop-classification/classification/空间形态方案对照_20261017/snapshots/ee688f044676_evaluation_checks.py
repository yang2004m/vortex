"""Scientific invariant checks for supplementary evaluation protocols.

Pure protocol checks need NumPy/OpenCV, but do not import torch. Optional model
checks validate logits, target-class selection and custom-matmul FLOP coverage.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from map_evaluation import (
    MAP_ORDER, HEATMAP_THRESHOLDS, IOU_THRESHOLDS, cache_records,
    classification_forward, component_boxes, extract_maps, load_checkpoint_model,
    load_grayscale, load_protocol, minmax_normalize, pixels_to_tensor,
    pooled_metrics, scale_boxes, write_json,
)
from robustness import default_conditions, perturb_pixels, classification_pairs


def protocol_checks(project_root=None):
    protocol = load_protocol(project_root)
    passed = []
    gt = [[0, 0, 1, 1]]
    equal = [{"component_id": 1, "box": [0, 0, 2, 1]}]
    assert protocol.box_iou(equal[0]["box"], gt[0]) == .5
    assert protocol.deterministic_match(equal, gt, .5) == []
    greater = [{"component_id": 1, "box": [0, 0, 1.99, 1]}]
    assert len(protocol.deterministic_match(greater, gt, .5)) == 1
    passed.append("strict IoU > threshold; exact equality never matched")

    predictions = [{"component_id": 1, "box": [0, 0, 10, 10]},
                   {"component_id": 2, "box": [0, 0, 5, 10]}]
    boxes = [[0, 0, 6, 10], [4, 0, 10, 10]]
    matches = protocol.deterministic_match(predictions, boxes, .3)
    assert len(matches) == 2
    assert len({m["component_id"] for m in matches}) == len(matches)
    assert len({m["gt_index"] for m in matches}) == len(matches)
    assert {(m["component_id"], m["gt_index"]) for m in matches} == {(1, 1), (2, 0)}
    passed.append("maximum-cardinality one-to-one matching avoids greedy undercount")

    value = np.zeros((4, 4), dtype=np.float32)
    value[1, 1] = value[2, 2] = .2
    components = component_boxes(value, .2)
    assert len(components) == 1 and components[0]["box"] == [1., 1., 3., 3.]
    assert components[0]["component_area_pixels"] == 2
    assert component_boxes(value, .21) == []
    assert component_boxes(minmax_normalize(np.ones((4, 4))), .2) == []
    passed.append("heatmap >= threshold, 8-connectivity, exclusive maxima, constant-map handling")

    scaled = scale_boxes([[10., 20., 100., 80.]], (200, 100), (440, 440))
    np.testing.assert_allclose(scaled, [[22., 88., 220., 352.]], rtol=0, atol=1e-12)
    assert .2 in HEATMAP_THRESHOLDS and .5 in IOU_THRESHOLDS
    assert len(HEATMAP_THRESHOLDS) == 10 and len(IOU_THRESHOLDS) == 9
    passed.append("coordinates scale separately along width/height; prescribed threshold grid includes paper point")

    pooled = pooled_metrics([{"tp": 1, "fp": 9, "fn": 0, "gt_count": 1, "prediction_count": 10},
                            {"tp": 1, "fp": 0, "fn": 1, "gt_count": 2, "prediction_count": 1}])
    assert pooled["precision"] == 2 / 11 and pooled["recall"] == 2 / 3
    passed.append("micro localization metrics pool box counts instead of averaging image F1")

    pixels = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
    for condition in default_conditions():
        first = perturb_pixels(pixels, condition, {"path": "same_image"}, 26)
        second = perturb_pixels(pixels, condition, {"path": "same_image"}, 26)
        np.testing.assert_array_equal(first, second)
        assert first.shape == pixels.shape and first.dtype == np.float32
        assert np.isfinite(first).all() and first.min() >= 0 and first.max() <= 1
        if condition["family"] == "clean":
            np.testing.assert_array_equal(first, pixels)
    passed.append("all synthetic corruptions deterministic, finite, clipped and clean paired baseline exact")

    clean = [{"id": "a", "filename": "a.jpg", "label": 1, "pred_cls": 1,
              "correct": 1, "true_class_probability": .9},
             {"id": "b", "filename": "b.jpg", "label": 0, "pred_cls": 1,
              "correct": 0, "true_class_probability": .2}]
    corrupt = [{**clean[1], "pred_cls": 0, "correct": 1, "true_class_probability": .8},
               {**clean[0], "pred_cls": 0, "correct": 0, "true_class_probability": .2}]
    pairs, summary = classification_pairs(clean, corrupt, "test", 26)
    assert len(pairs) == 2 and summary["accuracy_difference"] == 0
    assert summary["clean_wrong_corrupt_right"] == summary["clean_right_corrupt_wrong"] == 1
    passed.append("paired statistics match IDs rather than relying on array order")
    return passed


def model_checks(model, sample_tensor):
    import torch
    passed = []
    model.eval()
    initial_flags = {name: module.training for name, module in model.named_modules()}
    initial_hooks = [len(block.attn._forward_hooks) for block in model.blocks]
    with torch.inference_mode():
        classifier_logits = classification_forward(model, sample_tensor)
        fixed = extract_maps(model, sample_tensor, "fixed", 1)
        predicted = extract_maps(model, sample_tensor, "predicted", 1)
    torch.testing.assert_close(classifier_logits, fixed["logits"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(predicted["logits"], fixed["logits"], rtol=0, atol=0)
    assert {name: module.training for name, module in model.named_modules()} == initial_flags
    assert [len(block.attn._forward_hooks) for block in model.blocks] == initial_hooks
    passed.append("classification logits equal feature-head logits; module flags and temporary hooks restored")

    assert bool((fixed["selected_class"] == 1).all())
    torch.testing.assert_close(predicted["selected_class"], predicted["pred_cls"])
    assert set(fixed["maps"]) == set(MAP_ORDER)
    for name in MAP_ORDER:
        assert fixed["maps"][name].shape == (sample_tensor.shape[0], 1, *sample_tensor.shape[-2:])
        assert bool(torch.isfinite(fixed["maps"][name]).all())
    native_saf = fixed["saf_all"][:, 1:2]
    torch.testing.assert_close(fixed["maps_native"]["M0_SAF_only"], native_saf.relu())
    torch.testing.assert_close(fixed["maps_native"]["M1_SA_x_SAF"], (fixed["sa"] * native_saf).relu())
    torch.testing.assert_close(fixed["maps_native"]["M2_PSA_only"], fixed["psa"].relu())
    torch.testing.assert_close(fixed["maps_native"]["M3_PSA_x_SAF"], (fixed["psa"] * native_saf).relu())
    passed.append("fixed vortex target versus predicted diagnostic class selection; four-map algebra verified")

    passed.extend(synthetic_torch_checks(sample_tensor.device))
    return passed


def synthetic_torch_checks(device="cpu"):
    """Small analytical FLOP gates; no data/checkpoint/training dependencies."""
    import torch
    from complexity import dispatch_flops
    passed = []
    a = torch.ones((2, 3, 4), device=device)
    b = torch.ones((2, 4, 5), device=device)
    flops = dispatch_flops(lambda _: a @ b, a)
    # B=2,M=3,K=4,N=5: 2*2*3*4*5=240 FLOPs.
    assert flops["counted_flops"] == 240 and flops["counted_macs"] == 120
    assert sum(flops["counted_calls"].get(name, 0) for name in ("aten.bmm.default", "aten.matmul.default")) == 1
    passed.append("custom bmm without module hooks: analytical 120 MACs / 240 FLOPs")
    linear = torch.nn.Linear(4, 5, bias=True).to(device).eval()
    x = torch.ones((2, 3, 4), device=device)
    linear_flops = dispatch_flops(linear, x)
    # 6 output vectors: 6*4*5*2=240 plus 6*5 bias additions.
    assert linear_flops["counted_macs"] == 120 and linear_flops["counted_flops"] == 270
    passed.append("linear multiply-add and fused bias: analytical 120 MACs / 270 FLOPs")
    conv = torch.nn.Conv2d(2, 3, kernel_size=3, bias=True).to(device).eval()
    image = torch.ones((1, 2, 8, 8), device=device)
    conv_flops = dispatch_flops(conv, image)
    # 1*3*6*6 outputs; each 2*3*3 multiply-adds and one bias addition.
    assert conv_flops["counted_macs"] == 1944 and conv_flops["counted_flops"] == 3996
    passed.append("conv2d multiply-add and bias: analytical 1944 MACs / 3996 FLOPs")
    return passed


def audit_localization_output(output_dir, expected_images=None):
    output_dir = Path(output_dir)
    with (output_dir / "per_image_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (output_dir / "summary_metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        summary = list(csv.DictReader(handle))
    unique = {(r["id"], r["map"]) for r in rows}
    assert len(unique) == len(rows)
    cases = list(cache_records(output_dir / "cache"))
    count = len(cases)
    assert len(rows) == count * 4 and len(summary) == 4
    if expected_images is not None:
        assert count == expected_images
    for row in rows:
        tp, fp, fn = [int(row[k]) for k in ("tp", "fp", "fn")]
        assert min(tp, fp, fn) >= 0
        assert tp + fp == int(row["prediction_count"])
        assert tp + fn == int(row["gt_count"])
    for row in summary:
        matching = [r for r in rows if r["map"] == row["map"]]
        for field in ("tp", "fp", "fn", "prediction_count", "gt_count"):
            assert int(row[field]) == sum(int(r[field]) for r in matching)
    for _meta, maps in cases:
        for value in maps.values():
            assert np.isfinite(value).all() and value.min() >= 0 and value.max() <= 1.000001
    return [f"{count} cached images; four-map counts, pooled metrics and heatmap bounds reconcile"]


def run_checks(output_path, project_root=None, model=None, sample_tensor=None,
               localization_output=None, expected_images=None, include_synthetic_torch=False):
    checks = protocol_checks(project_root)
    if model is not None:
        if sample_tensor is None:
            raise ValueError("Model checks need a sample tensor")
        checks.extend(model_checks(model, sample_tensor))
    elif include_synthetic_torch:
        checks.extend(synthetic_torch_checks("cpu"))
    if localization_output is not None:
        checks.extend(audit_localization_output(localization_output, expected_images))
    report = {"status": "passed", "checks": checks, "check_count": len(checks),
              "model_checks_run": model is not None, "output_audit_run": localization_output is not None}
    report["synthetic_torch_checks_run"] = model is not None or include_synthetic_torch
    write_json(output_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--output", required=True)
    parser.add_argument("--checkpoint")
    parser.add_argument("--image")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--localization-output")
    parser.add_argument("--expected-images", type=int)
    parser.add_argument("--synthetic-torch", action="store_true", help="Tiny analytical CPU FLOP checks")
    args = parser.parse_args()
    model, tensor = None, None
    if args.checkpoint:
        if not args.image:
            parser.error("--image required with --checkpoint")
        model, _classes, _report = load_checkpoint_model(args.project_root, args.checkpoint, args.device,
                                                        for_localization=True)
        tensor = pixels_to_tensor(load_grayscale(args.image)[0]).to(args.device)
    report = run_checks(args.output, args.project_root, model, tensor, args.localization_output,
                        args.expected_images, args.synthetic_torch)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
