"""Independent bounded acceptance checks; never changes runtime code or old data."""
from __future__ import annotations

import csv
import copy
import gc
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import run_experiment as run
import geometry_model as gm
import evaluate_geometry as evaluation
import numpy as np
import torch
from PIL import Image


def magnitude(value):
    assert value is not None and bool(torch.isfinite(value).all())
    total = float(value.detach().abs().sum())
    assert total > 0
    return total


def main():
    target = ROOT / "review" / "independent_p1_core.json"
    result = {"status": "RUNNING", "started_at": datetime.now(timezone.utc).isoformat(),
              "reviewer": "geometry_design_audit", "checks": {}}
    began = time.perf_counter()
    try:
        config = run.configuration()
        run.configure_runtime(config)
        result["source_sha256_started"] = run.current_sources()
        core_paths = [ROOT / "code" / name for name in ("run_experiment.py", "geometry_model.py", "geometry_features.py")]
        result["core_source_sha256_started"] = {str(path): gm.sha256_file(path) for path in core_paths}
        result["independent_script_sha256"] = gm.sha256_file(__file__)
        assert torch.cuda.is_available()
        device = torch.device("cuda:0")
        rows, digest = run.manifest()
        assert digest == config["expected_data_sha256"]
        assert gm.sha256_file(gm.SOURCE_CHECKPOINT) == config["source_checkpoint_sha256"]
        old, matcher = evaluation.load_legacy(ROOT.parent)
        val, loc, negatives, signatures = evaluation.input_records(ROOT.parent, old, config)
        result["data_sha256"] = digest
        result["source_checkpoint_sha256"] = config["source_checkpoint_sha256"]
        result["checks"]["unchanged_data_5475_loc39_boxes45_negative40"] = True

        # Compare the two actual preprocessing entry points on every image,
        # rather than inferring commutativity from the stored image mode.
        paths = {row["absolute_path"] for row in rows}
        paths.update(row["path"] for row in loc)
        transform = run.legacy.build_transforms(False)
        modes, mismatches, maximum = {}, [], 0.0
        for index, path in enumerate(sorted(paths), 1):
            with Image.open(path) as stream:
                modes[stream.mode] = modes.get(stream.mode, 0) + 1
                train_tensor = transform(stream.convert("RGB"))
            pixels, _ = old.load_grayscale(path, 440)
            eval_tensor = old.pixels_to_tensor(pixels)[0]
            delta = float((train_tensor - eval_tensor).abs().max())
            maximum = max(maximum, delta)
            if not torch.equal(train_tensor, eval_tensor):
                mismatches.append({"path": path, "max_abs_difference": delta})
            if index % 1000 == 0:
                print("preprocessing", index, "/", len(paths), flush=True)
        result["preprocessing"] = {"image_count": len(paths), "stored_modes": modes,
                                   "mismatch_count": len(mismatches), "maximum_absolute_difference": maximum,
                                   "mismatches_first20": mismatches[:20]}
        assert not mismatches, "Actual train/evaluation preprocessing differs"
        result["checks"]["all_actual_unaugmented_preprocessing_bitwise_equal"] = True

        selected = [next(row for row in rows if row["split"] == "train" and row["class_id"] == label)
                    for label in (0, 1)]
        dataset = run.legacy.PairedDataset(selected)
        inputs = torch.stack([dataset[i][0] for i in range(len(dataset))]).to(device)
        labels = torch.tensor([row["class_id"] for row in dataset.rows], device=device)
        result["gpu_inputs"] = [{"path": row["absolute_path"], "sha256": row["sha256"]}
                                for row in dataset.rows]
        reference = gm._source_module().build_source_model()
        source_payload = torch.load(gm.SOURCE_CHECKPOINT, map_location="cpu", weights_only=False)
        reference.load_state_dict(source_payload["model"], strict=True)
        del source_payload
        reference = reference.to(device).eval()
        baseline = gm.build_model(gm.SOURCE_CHECKPOINT, "baseline", config["seed"], device).eval()
        geometry = gm.build_model(gm.SOURCE_CHECKPOINT, "geometry", config["seed"], device).eval()
        initial = run.state_sha256(baseline.state_dict())
        assert initial == run.state_sha256(geometry.state_dict())
        result["paired_initial_state_sha256"] = initial
        equalities = []
        for sample in range(len(inputs)):
            xx = inputs[sample:sample + 1]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                expected = old.extract_maps(reference, xx)
                for model in (baseline, geometry):
                    model.set_geometry_strength(0.)
                    actual = model.forward_bundle(xx, return_maps=True)
                    torch.testing.assert_close(actual["logits"], expected["logits"], rtol=0, atol=0)
                    for key in gm.MAP_ORDER:
                        torch.testing.assert_close(actual["maps_native"][key], expected["maps_native"][key], rtol=0, atol=0)
                        torch.testing.assert_close(actual["maps"][key], expected["maps"][key], rtol=0, atol=0)
                    assert actual["geometry_full"].dtype == torch.float32
                    assert actual["geometry_targets"].dtype == torch.float32
                    assert actual["connection_bias"].dtype == torch.float32
                    equalities.append({"sample": sample, "arm": model.arm, "logits_and_8maps": "bitwise_equal"})
        result["cuda_fp16_original_equivalence"] = equalities
        result["checks"]["cuda_fp16_zero_prior_bitwise_original_logits_native_resized_maps"] = True
        del reference, baseline, expected, actual
        gc.collect()
        torch.cuda.empty_cache()

        geometry.set_geometry_strength(.5).train()
        with torch.autocast("cuda", dtype=torch.float16):
            bundle = geometry.forward_bundle(inputs)
            ce = torch.nn.functional.cross_entropy(bundle["logits"], labels)
            losses = geometry.geom_loss(bundle)
        assert all(value.dtype == torch.float32 and bool(torch.isfinite(value)) for value in losses.values())
        params = (geometry.geometry_input.weight, geometry.blocks[0].attn.qkv.weight,
                  geometry.patch_embed.proj.weight, geometry.geometry_head.weight, geometry.head.weight)
        names = ("geometry_input", "first_spatial_qkv", "patch_embed", "geometry_head", "classifier")
        auxiliary_grad = torch.autograd.grad(.1 * losses["total"], params, retain_graph=True, allow_unused=True)
        ce_grad = torch.autograd.grad(ce, params, retain_graph=True, allow_unused=True)
        aux_norm = {name: magnitude(value) for name, value in zip(names[:4], auxiliary_grad[:4])}
        assert auxiliary_grad[4] is None
        ce_norm = {name: magnitude(value) for name, value in zip(names, ce_grad) if name != "geometry_head"}
        assert ce_grad[3] is None
        result["separate_gradient_l1"] = {"auxiliary": aux_norm, "classification": ce_norm}
        result["checks"]["aux_and_ce_both_reach_backbone_and_geometry_adapter"] = True
        result["checks"]["aux_reaches_aux_head_without_direct_classifier_supervision"] = True
        del bundle, ce, losses, auxiliary_grad, ce_grad
        geometry.zero_grad(set_to_none=True)
        optimizer = torch.optim.AdamW(geometry.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
        scaler = torch.amp.GradScaler("cuda", enabled=True)
        weights = torch.ones(2, device=device)
        before = run.state_sha256(geometry.state_dict())
        step = run.step(geometry, inputs.cpu(), labels.cpu(), optimizer, scaler, weights, config, device)
        after = run.state_sha256(geometry.state_dict())
        assert before != after
        assert np.isfinite(step["gradient_norm"])
        result["independent_real_amp_step"] = {key: value for key, value in step.items() if key != "logits"}
        result["checks"]["real_amp_update_finite_with_retry_contract"] = True
        geometry.eval()
        with torch.inference_mode():
            expected = geometry.forward_bundle(inputs[:1], return_maps=True)
        checkpoint = ROOT / "review" / ("真实路径_严格重载检查_" + str(time.time_ns()) + ".pt")
        payload = {"model": geometry.state_dict(), "arm": "geometry", "seed": config["seed"],
                   "metadata": {"geometry_strength": .5}, "config": config, "epoch": -1,
                   "purpose": "independent one-step acceptance only; not an experiment result"}
        run.atomic_save(checkpoint, payload)
        loaded, restored_payload = gm.load_checkpoint(checkpoint, device)
        assert loaded.geometry_strength == .5 and loaded.arm == "geometry"
        with torch.inference_mode():
            actual = loaded.forward_bundle(inputs[:1], return_maps=True)
        torch.testing.assert_close(actual["logits"], expected["logits"], rtol=0, atol=0)
        for key in gm.MAP_ORDER:
            torch.testing.assert_close(actual["maps_native"][key], expected["maps_native"][key], rtol=0, atol=0)
            torch.testing.assert_close(actual["maps"][key], expected["maps"][key], rtol=0, atol=0)
        result["unicode_checkpoint"] = {"path": str(checkpoint), "sha256": gm.sha256_file(checkpoint),
                                        "strength_restored": .5, "logits_and_8maps": "bitwise_equal"}
        result["checks"]["new_unicode_checkpoint_binary_atomic_save_strict_reload_bitwise"] = True
        # Exercise the overflow branch deliberately, including a stochastic
        # forward, and compare with one clean lower-scale optimizer update.
        class RetryProbe(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(4, 2)

            def forward_bundle(self, xx, return_maps=False):
                return {"logits": self.linear(torch.nn.functional.dropout(xx, .5, True))}

            def geom_loss(self, bundle):
                return {"total": bundle["logits"].float().sum() * 0.}

        probe = RetryProbe().to(device)
        retry_probe = copy.deepcopy(probe)
        probe_inputs = torch.arange(16, dtype=torch.float32).reshape(4, 4) / 8
        probe_labels = torch.tensor([0, 1, 0, 1])
        rng = run.legacy._rng_state()
        clean_optimizer = torch.optim.AdamW(probe.parameters(), lr=.001)
        clean_scaler = torch.amp.GradScaler("cuda", init_scale=64.)
        clean = run.step(probe, probe_inputs, probe_labels, clean_optimizer, clean_scaler, weights, config, device)
        clean_rng = run.legacy._rng_state()
        attempts = [0]
        def one_overflow(gradient):
            attempts[0] += 1
            return torch.full_like(gradient, float("inf")) if attempts[0] == 1 else gradient
        hook = retry_probe.linear.weight.register_hook(one_overflow)
        run.legacy._restore_rng(rng)
        retry_optimizer = torch.optim.AdamW(retry_probe.parameters(), lr=.001)
        retry_scaler = torch.amp.GradScaler("cuda", init_scale=128.)
        retried = run.step(retry_probe, probe_inputs, probe_labels, retry_optimizer, retry_scaler, weights, config, device)
        after_rng = run.legacy._rng_state()
        hook.remove()
        assert clean["retries"] == 0 and retried["retries"] == 1
        torch.testing.assert_close(clean["logits"], retried["logits"], rtol=0, atol=0)
        for key, tensor in probe.state_dict().items():
            torch.testing.assert_close(tensor, retry_probe.state_dict()[key], rtol=0, atol=0)
        assert torch.equal(clean_rng["cpu"], after_rng["cpu"])
        assert all(torch.equal(a, b) for a, b in zip(clean_rng["cuda"], after_rng["cuda"]))
        assert all(float(state["step"]) == 1 for state in retry_optimizer.state.values())
        result["checks"]["forced_amp_overflow_replays_rng_and_exactly_one_optimizer_update"] = True
        result["forced_amp_retry"] = {"clean_scale": clean_scaler.get_scale(), "retried_scale": retry_scaler.get_scale(),
                                      "retries": retried["retries"], "parameter_and_rng_equality": "bitwise"}
        result["source_sha256_at_core_test"] = run.current_sources()
        result["core_source_sha256_finished"] = {str(path): gm.sha256_file(path) for path in core_paths}
        assert result["core_source_sha256_finished"] == result["core_source_sha256_started"], "Core sources changed during independent test"
        result["noncore_files_changed_during_core_test"] = [path for path in set(result["source_sha256_started"]) | set(result["source_sha256_at_core_test"])
            if result["source_sha256_started"].get(path) != result["source_sha256_at_core_test"].get(path)]
        result["maximum_cuda_allocated"] = torch.cuda.max_memory_allocated(device)
        result["status"] = "PASS_CORE_PENDING_FINAL_SOURCE_FREEZE"
    except BaseException as error:
        result.update(status="FAIL", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        result["duration_seconds"] = time.perf_counter() - began
        result["completed_at"] = datetime.now(timezone.utc).isoformat()
        run.write_json(target, result)
        print(json.dumps({"status": result["status"], "report": str(target),
                          "checks": result["checks"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
