"""Preflight gates for source equivalence, pairing, and weighted accumulation."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import time
from pathlib import Path

import torch
from torch import nn

from backbone_variants import (VARIANTS, AblationBlock, SupplementBackbone, build_source_model,
    build_canonical_state, build_variant, parameter_report)
from training import weighted_microbatch_step, epoch_order, isolated_cpu_rng, build_transforms, source_hashes


def _assert_close(left, right, name, atol=1e-6, rtol=1e-5):
    if not torch.allclose(left, right, atol=atol, rtol=rtol):
        difference = float((left - right).abs().max())
        raise AssertionError(f"{name}: max_abs_error={difference}")
    return dict(max_abs_error=float((left - right).abs().max()), passed=True)


def check_source_equivalence(device="cpu", seed=26):
    torch.manual_seed(seed)
    original = build_source_model().to(device)
    wrapped = SupplementBackbone(copy.deepcopy(original), "spatial_channel").to(device)
    x = torch.randn(1, 1, 440, 440, device=device)
    results = {}
    for training in (True, False):
        original.train(training); wrapped.train(training)
        with torch.no_grad():
            source_result = original(x)
            source_logits = source_result if training else source_result[0]
            wrapper_logits = wrapped.forward_logits(x)
        results["train" if training else "eval"] = _assert_close(source_logits, wrapper_logits, "source_logits")
    del original, wrapped
    gc.collect()
    return results


def check_initialization_and_geometry(seed=26):
    canonical = build_canonical_state(seed)
    reports = []
    expected = dict(spatial_only=25683458, channel_only=25683458,
                    spatial_channel=34096642, parallel_spatial_channel=34096642)
    for variant in VARIANTS:
        model = build_variant(variant, seed, canonical)
        report = parameter_report(model)
        if report["total_parameters"] != expected[variant]:
            raise AssertionError(f"Parameter budget changed: {report}")
        for key, value in model.state_dict().items():
            if not torch.equal(value.cpu(), canonical[key]):
                raise AssertionError(f"Unpaired initialization {variant}:{key}")
        report["all_active_tensors_bitwise_canonical"] = True
        reports.append(report)
        del model
        gc.collect()
    del canonical
    return reports


def check_branch_removal(device="cpu", seed=26):
    canonical = build_canonical_state(seed)
    result = {}
    for removed, variant in (("channel", "spatial_only"), ("spatial", "channel_only")):
        full = build_variant("spatial_channel", seed, canonical).to(device).eval()
        reduced = build_variant(variant, seed, canonical).to(device).eval()
        with torch.no_grad():
            for block in full.blocks:
                branch = block.attn_chan if removed == "channel" else block.attn
                for parameter in branch.parameters():
                    parameter.zero_()
            x = torch.randn(1, 1, 440, 440, device=device)
            result[variant] = _assert_close(full(x), reduced(x), f"zero_{removed}_branch")
        del full, reduced
        gc.collect()
    del canonical
    return result


def check_parallel_dependency():
    # An analytic block catches both the channel input and hidden residual changes.
    class Spatial(nn.Module):
        def forward(self, x):
            return (torch.full_like(x, 2.0),)
    class Channel(nn.Module):
        def forward(self, x):
            return (3 * x,)
    class ZeroMlp(nn.Module):
        def forward(self, x):
            return torch.zeros_like(x)
    source = nn.Module()
    source.norm1 = nn.Identity(); source.norm2 = nn.Identity(); source.norm3 = nn.Identity()
    source.attn = Spatial(); source.attn_chan = Channel()
    source.mlp = ZeroMlp(); source.drop_path = nn.Identity()
    serial = AblationBlock(copy.deepcopy(source), "spatial_channel")
    parallel = AblationBlock(source, "parallel_spatial_channel")
    x = torch.arange(12, dtype=torch.float32).reshape(1, 3, 4)
    serial_expected, parallel_expected = x.clone(), x.clone()
    serial_expected[:, :1] = parallel_expected[:, :1] = 2 * x[:, :1] + 2
    serial_expected[:, 1:] = 5 * x[:, 1:] + 8
    parallel_expected[:, 1:] = 5 * x[:, 1:] + 2
    return dict(serial=_assert_close(serial(x), serial_expected, "serial_double_residual", atol=0, rtol=0),
                parallel=_assert_close(parallel(x), parallel_expected, "parallel_original_channel_input", atol=0, rtol=0),
                same_modules_and_residual_counts=True, same_mlp_positions=True,
                interpretation="serial spatial-to-channel dependency control")


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(7, 9), nn.GELU(), nn.Linear(9, 2))

    def forward_logits(self, x):
        return self.layers(x)


def check_weighted_accumulation():
    """Uneven label mix and tail size catch incorrect mean/microbatch scaling."""
    torch.manual_seed(26)
    result = {}
    for count, micro in ((8, 3), (5, 2)):
        full = TinyClassifier()
        accumulated = copy.deepcopy(full)
        inputs = torch.randn(count, 7)
        targets = torch.tensor(([0, 1, 1, 0, 1, 1, 1, 0])[:count])
        weights = torch.tensor([1.13943808532778, 0.890968266883645])
        opt_full = torch.optim.AdamW(full.parameters(), lr=1e-4, weight_decay=0.05)
        opt_micro = torch.optim.AdamW(accumulated.parameters(), lr=1e-4, weight_decay=0.05)
        opt_full.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(full.forward_logits(inputs), targets, weight=weights).backward()
        opt_full.step()
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        weighted_microbatch_step(accumulated, inputs, targets, opt_micro, scaler, weights,
                                micro, torch.device("cpu"), False)
        differences = [_assert_close(a, b, "weighted_gradient_accumulation", atol=1e-7)
                       for a, b in zip(full.parameters(), accumulated.parameters())]
        # AdamW's first update can hide a uniformly mis-scaled gradient. Check
        # the raw gradients as well as the updated parameters.
        gradient_differences = [_assert_close(a.grad, b.grad, "weighted_raw_gradient", atol=1e-7)
                                for a, b in zip(full.parameters(), accumulated.parameters())]
        result[f"effective_{count}_micro_{micro}"] = dict(passed=True,
            max_abs_error=max(row["max_abs_error"] for row in differences),
            raw_gradient_max_abs_error=max(row["max_abs_error"] for row in gradient_differences))
    return result


def check_paired_schedule():
    # Orders do not depend on architecture or global RNG state.
    expected = epoch_order(4380, 26, 7)
    torch.manual_seed(999)
    repeated = epoch_order(4380, 26, 7)
    if expected != repeated or len(set(expected)) != 4380:
        raise AssertionError("Paired epoch sampler is not a permutation")
    if expected == epoch_order(4380, 42, 7):
        raise AssertionError("Different seeds have the same schedule")
    from PIL import Image
    image = Image.new("RGB", (450, 420), (100, 140, 180))
    transform = build_transforms(True)
    global_rng = torch.random.get_rng_state().clone()
    with isolated_cpu_rng(2026):
        first = transform(image)
    if not torch.equal(global_rng, torch.random.get_rng_state()):
        raise AssertionError("Augmentation altered model CPU RNG")
    with isolated_cpu_rng(2026):
        repeated = transform(image)
    _assert_close(first, repeated, "paired_augmentation", atol=0.0, rtol=0.0)
    return dict(paired_order=True, paired_augmentation=True, model_rng_preserved=True)


def run_checks(device="cpu"):
    torch.set_num_threads(8)
    began = time.perf_counter()
    hashes_before = source_hashes()
    report = dict(source_equivalence=check_source_equivalence(device),
                  initialization_and_geometry=check_initialization_and_geometry(),
                  branch_removal=check_branch_removal(device),
                  parallel_dependency=check_parallel_dependency(),
                  weighted_accumulation=check_weighted_accumulation(),
                  paired_schedule=check_paired_schedule())
    if source_hashes() != hashes_before:
        raise RuntimeError("Training source files changed while preflight checks were running")
    report.update(passed=True, device=device, source_hashes=hashes_before,
                  duration_seconds=time.perf_counter() - began)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_checks(args.device)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
