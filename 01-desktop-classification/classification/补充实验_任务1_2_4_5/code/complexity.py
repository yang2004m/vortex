"""Batch-one complexity with explicit FLOP and synchronized latency scopes.

FLOPs here count matrix multiplication and convolution multiply-adds (2 each)
plus their fused bias additions. Custom QK/AV, channel attention, q@Wc/k@Wc and
PSA q2@k2 are included through ATen dispatch, rather than module-only hooks.
Pointwise/nonlinear/normalization/reduction/interpolation operations are listed
as outside this conventional FLOP scope, never silently claimed as counted.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import time
from pathlib import Path

import numpy as np

from map_evaluation import (
    MAP_ORDER, as_localization_model, classification_forward, component_boxes, extract_maps,
    load_checkpoint_model, load_grayscale, minmax_normalize, pixels_to_tensor,
    write_csv, write_json,
)


FLOP_CONVENTION = {
    "multiply_add": "2 floating-point operations per multiply-accumulate",
    "included": "ATen matmul,mm,bmm,addmm,linear,conv2d,convolution; all custom attention matrix multiplications included",
    "bias": "one addition per fused linear/convolution output element",
    "excluded": "softmax, GELU, LayerNorm, elementwise residual/scaling, reductions, ReLU, resize, CPU postprocessing",
    "reported_quantity": "matrix+convolution FLOPs under the declared conventional scope; not all scalar operations",
    "macs": "matrix+convolution MACs; excludes separately counted bias additions",
}


def dispatch_flops(function, tensor):
    """Count actual forward matrix dimensions, including non-module matmuls."""
    import torch
    from torch.utils._python_dispatch import TorchDispatchMode

    class MatrixConvCounter(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.counts = collections.Counter()
            self.calls = collections.Counter()
            self.other = collections.Counter()
            self.macs = 0

        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            result = function(*args, **kwargs)
            name = str(function)
            macs, bias = 0, 0
            if name in {"aten.matmul.default", "aten.mm.default", "aten.bmm.default", "aten.mv.default", "aten.dot.default"}:
                a, b = args[:2]
                # Every output element is a length-K dot product, including
                # vector cases and broadcast batch dimensions.
                macs = int(result.numel() * a.shape[-1])
            elif name == "aten.addmm.default":
                _input, a, b = args[:3]
                macs = int(a.shape[-2] * a.shape[-1] * b.shape[-1])
                if float(kwargs.get("beta", 1)) != 0:
                    bias = int(result.numel())
            elif name == "aten.linear.default":
                input_tensor, weight = args[:2]
                bias_tensor = args[2] if len(args) > 2 else kwargs.get("bias")
                macs = int(result.numel() * input_tensor.shape[-1])
                if bias_tensor is not None:
                    bias = int(result.numel())
            elif name in {"aten.convolution.default", "aten._convolution.default", "aten.conv1d.default", "aten.conv2d.default", "aten.conv3d.default"}:
                _input, weight, bias_tensor = args[:3]
                transposed = (bool(args[6]) if len(args) > 6 else bool(kwargs.get("transposed", False))) if "convolution" in name else False
                if transposed:
                    self.other[name + ":transposed-not-counted"] += 1
                    return result
                kernel = math.prod(weight.shape[2:])
                # weight.shape[1] already equals input_channels/groups.
                macs = int(result.numel() * weight.shape[1] * kernel)
                if bias_tensor is not None:
                    bias = int(result.numel())
            else:
                self.other[name] += 1
            if macs or bias:
                self.macs += macs
                self.counts[name] += 2 * macs + bias
                self.calls[name] += 1
            return result

    counter = MatrixConvCounter()
    with torch.inference_mode(), counter:
        function(tensor)
    # bmm must appear for original/equivalent attention. If compilation changes
    # dispatch into a fused SDPA operator, it is explicitly identified below.
    unsupported_attention = [name for name in counter.other if "scaled_dot_product" in name or "flash_attention" in name]
    return {"counted_flops": int(sum(counter.counts.values())), "counted_macs": int(counter.macs),
            "flops_by_operator": dict(counter.counts), "counted_calls": dict(counter.calls),
            "outside_scope_operator_calls": dict(counter.other),
            "unsupported_fused_attention_operators": unsupported_attention,
            "attention_matrix_multiplications_covered": not unsupported_attention,
            "convention": FLOP_CONVENTION}


def latency_measurements(function, tensor, warmup=20, repetitions=100):
    import torch
    if repetitions < 2 or warmup < 1:
        raise ValueError("Use at least one warmup and two measured repetitions")
    is_cuda = tensor.device.type == "cuda"
    def synchronize():
        if is_cuda:
            torch.cuda.synchronize(tensor.device)
    samples = []
    with torch.inference_mode():
        for _ in range(warmup):
            function(tensor)
        synchronize()
        if is_cuda:
            torch.cuda.reset_peak_memory_stats(tensor.device)
        for _ in range(repetitions):
            synchronize()
            start = time.perf_counter()
            result = function(tensor)
            synchronize()
            samples.append((time.perf_counter() - start) * 1000.0)
            del result
    array = np.asarray(samples, dtype=np.float64)
    summary = {"warmup_count": warmup, "repetition_count": repetitions,
               "mean_ms": float(array.mean()), "std_ms": float(array.std(ddof=1)),
               "median_ms": float(np.median(array)), "p90_ms": float(np.quantile(array, .9)),
               "min_ms": float(array.min()), "max_ms": float(array.max()),
               "median_absolute_deviation_ms": float(np.median(np.abs(array - np.median(array)))),
               "peak_allocated_gpu_bytes": int(torch.cuda.max_memory_allocated(tensor.device)) if is_cuda else None,
               "synchronization": "torch.cuda.synchronize before+after each measurement" if is_cuda else "CPU perf_counter"}
    return samples, summary


def localization_forward_postprocess(model, tensor, target_class=1, map_names=MAP_ORDER, threshold=.2):
    result = extract_maps(model, tensor, "fixed", target_class)
    boxes = {}
    for name in map_names:
        value = result["maps"][name][0, 0].float().cpu().numpy()
        boxes[name] = component_boxes(minmax_normalize(value), threshold)
    return boxes


def measure_complexity(model, sample_tensor, output_dir, warmup=20, repetitions=100,
                       include_localization=True, target_class=1, name=None,
                       checkpoint_report=None, postprocess_maps=("M3_PSA_x_SAF",)):
    """Compare scopes on the same model/device/input, float32, batch size one.

    Input tensors are already resized/normalized and resident on the device.
    File I/O, decode, and preprocessing are excluded from all three scopes.
    Complete pipeline timing includes CPU transfer + minmax + component boxes.
    GT matching is an evaluation operation and is excluded from inference.
    """
    import torch
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.eval()
    if sample_tensor.ndim != 4 or sample_tensor.shape[0] != 1:
        raise ValueError("Complexity requires [1,C,H,W]")
    if sample_tensor.dtype != torch.float32:
        raise ValueError("Complexity requires float32, no autocast")
    scopes = {"classification_forward": lambda value: classification_forward(model, value)}
    descriptions = {"classification_forward": "backbone+patch classifier, PSA reconstruction skipped"}
    if include_localization:
        localization_model = as_localization_model(model, sample_tensor=sample_tensor)
        scopes["localization_forward_four_maps"] = lambda value: extract_maps(localization_model, value, "fixed", target_class)
        scopes["localization_with_postprocess"] = lambda value: localization_forward_postprocess(
            localization_model, value, target_class, postprocess_maps)
        descriptions["localization_forward_four_maps"] = "features+SA/PSA+SAF+four resized maps, resident on device"
        descriptions["localization_with_postprocess"] = "same four-map forward + selected map CPU transfer,minmax,8-connected boxes"
    parameters = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    device = sample_tensor.device
    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    provenance = {"name": name or type(model).__name__, "model_type": type(model).__name__,
                  "checkpoint": checkpoint_report or getattr(model, "_supplement_load_report", {}),
                  "parameters": int(parameters), "trainable_parameters": int(trainable),
                  "device": str(device), "hardware": hardware, "torch": torch.__version__,
                  "cuda": torch.version.cuda, "dtype": str(sample_tensor.dtype),
                  "input_shape": list(sample_tensor.shape), "batch_size": 1,
                  "warmup": warmup, "repetitions": repetitions, "autocast": False,
                  "cudnn_benchmark": torch.backends.cudnn.benchmark,
                  "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
                  "tf32_cudnn": torch.backends.cudnn.allow_tf32,
                  "flop_convention": FLOP_CONVENTION, "postprocess_maps": list(postprocess_maps),
                  "scope_descriptions": descriptions,
                  "localization_model_conversion": getattr(localization_model, "_supplement_load_report", {}) if include_localization else None,
                  "exclusions": "input file I/O, decode, resize, normalization and GT matching"}
    write_json(output_dir / "protocol.json", provenance)
    rows, details, all_times = [], {}, []
    for scope, function in scopes.items():
        # The postprocessing scope has the same network FLOPs, plus excluded CPU
        # connected-component work. Count only its shared resident-device path.
        flop_function = scopes.get("localization_forward_four_maps", function) if scope == "localization_with_postprocess" else function
        flop_detail = dispatch_flops(flop_function, sample_tensor)
        samples, latency = latency_measurements(function, sample_tensor, warmup, repetitions)
        details[scope] = flop_detail
        rows.append({"model": provenance["name"], "scope": scope, "parameters": int(parameters),
                     "counted_flops": flop_detail["counted_flops"], "counted_macs": flop_detail["counted_macs"],
                     "gflops": flop_detail["counted_flops"] / 1e9,
                     "attention_matmul_covered": flop_detail["attention_matrix_multiplications_covered"],
                     "device": str(device), "hardware": hardware, "dtype": str(sample_tensor.dtype),
                     "batch_size": 1, **latency})
        all_times.extend({"model": provenance["name"], "scope": scope, "repetition": idx + 1,
                          "time_ms": value} for idx, value in enumerate(samples))
        print(f"Complexity {provenance['name']} / {scope}: {rows[-1]['gflops']:.4f} GFLOPs, {latency['median_ms']:.3f} ms median", flush=True)
    write_json(output_dir / "flop_operator_details.json", details)
    write_csv(output_dir / "complexity_summary.csv", rows)
    write_csv(output_dir / "latency_samples.csv", all_times)
    write_json(output_dir / "completion.json", {"status": "complete", "scopes": list(scopes), "training_count": 0})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repetitions", type=int, default=100)
    parser.add_argument("--classification-only", action="store_true")
    args = parser.parse_args()
    model, _classes, report = load_checkpoint_model(args.project_root, args.checkpoint, args.device)
    pixels, _original = load_grayscale(args.image)
    tensor = pixels_to_tensor(pixels).to(args.device)
    measure_complexity(model, tensor, args.output, args.warmup, args.repetitions,
                       not args.classification_only, checkpoint_report=report)


if __name__ == "__main__":
    main()
