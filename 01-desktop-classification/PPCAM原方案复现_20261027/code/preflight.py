"""CPU compatibility checks and a separately counted, discarded GPU trial."""
import argparse
import json
import statistics
import time
import numpy as np
import torch
from common import ROOT, now, read_csv, read_json, seed_all, sha, write_json
from model_adapter import build_model, ManifestDataset, logits_only, four_maps


def cpu_check():
    target = ROOT / "review/cpu_check.json"
    if target.exists():
        raise RuntimeError("CPU check exists; preserve its result")
    torch.set_num_threads(4)
    seed_all(26)
    model = build_model()
    checkpoint = torch.load(ROOT / "source_snapshot/historical_model_best.pth", map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(checkpoint["model"], strict=True)
    assert not incompatible.missing_keys and not incompatible.unexpected_keys
    assert all(torch.isfinite(t).all() for t in model.state_dict().values())
    row = read_csv(ROOT / "data/validation_edited603.csv")[0]
    x, _, _ = ManifestDataset([row])[0]
    x = x.unsqueeze(0)
    model.eval()
    with torch.no_grad():
        legacy_logits, legacy_saf = model(x)
        adapter_logits, maps, parts = four_maps(model, x)
    torch.testing.assert_close(adapter_logits, legacy_logits, rtol=0, atol=0)
    torch.testing.assert_close(maps["M0_SAF"], legacy_saf[:, 1:2], rtol=0, atol=0)
    np.testing.assert_allclose(maps["M3_PPCAM"].numpy(), np.maximum(parts["psa"].numpy() * parts["saf"].numpy(), 0), rtol=1e-6, atol=1e-8)
    # Verify source Block2's q/k/channel-attention coupling using NumPy arithmetic.
    captures = {}
    block = model.blocks[0]
    def spatial_hook(module, inp, output):
        captures.update(q=output[2].detach().numpy(), k=output[3].detach().numpy(), scale=float(output[4]))
    def channel_hook(module, inp, output):
        captures["c"] = output[1].detach().numpy()
    handles = [block.attn.register_forward_hook(spatial_hook), block.attn_chan.register_forward_hook(channel_hook)]
    with torch.no_grad():
        _, psa = block(torch.randn(1, 7, 512))
    for handle in handles:
        handle.remove()
    q2, k2 = captures["q"] @ captures["c"], captures["k"] @ captures["c"]
    scores = (q2 @ np.swapaxes(k2, -1, -2)) * captures["scale"]
    exponents = np.exp(scores - scores.max(axis=-1, keepdims=True))
    expected = (exponents / exponents.sum(axis=-1, keepdims=True)).mean(axis=1, keepdims=True)
    np.testing.assert_allclose(psa.numpy(), expected, rtol=2e-5, atol=2e-6)
    report = {"status": "PASS", "time": now(), "historical_state_keys": len(model.state_dict()),
              "parameters": sum(p.numel() for p in model.parameters()),
              "historical_checkpoint_sha256": sha(ROOT / "source_snapshot/historical_model_best.pth"),
              "strict_load": True, "classification_logits_exactly_preserved": True,
              "PSA_coupling_numpy_max_abs_difference": float(np.max(np.abs(psa.numpy() - expected))),
              "PPCAM_map": "ReLU(sum_over_8_layers(mean_over_heads(PSA))[CLS,patch] * class1_SAF)",
              "new_training_updates": 0, "automatic_localization_F1": False,
              "test_image_id": row["source_id"], "test_image_sha256": row["image_sha256"]}
    write_json(target, report)
    print(json.dumps(report, indent=2), flush=True)


def gpu_check():
    target = ROOT / "review/gpu_preflight.json"
    if target.exists():
        raise RuntimeError("GPU preflight exists; do not repeat updates silently")
    assert read_json(ROOT / "review/cpu_check.json")["status"] == "PASS"
    assert torch.cuda.is_available()
    torch.set_num_threads(4)
    rows = read_csv(ROOT / "data/train_5475.csv")
    seed_all(26)
    model = build_model().cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda")
    counts = np.bincount([int(r["class_label"]) for r in rows], minlength=2)
    weight = torch.tensor(counts.sum() / (2 * counts), dtype=torch.float32, device="cuda")
    criterion = torch.nn.CrossEntropyLoss(weight=weight)
    ds = ManifestDataset(rows, training=True)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False, num_workers=0, drop_last=True)
    torch.cuda.reset_peak_memory_stats()
    records = []
    successful = 0
    for step, (x, y, ids) in enumerate(loader, 1):
        if step > 24:
            raise RuntimeError("Too many preflight AMP attempts")
        torch.cuda.synchronize()
        begin = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        x, y = x.cuda(), y.cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = criterion(model(x), y)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        finite = all(p.grad is None or torch.isfinite(p.grad).all().item() for p in model.parameters())
        before_scale = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        torch.cuda.synchronize()
        record = {"attempt": step, "loss": loss.item(), "finite_gradients": finite,
                  "optimizer_update": scaler.get_scale() >= before_scale,
                  "seconds": time.perf_counter() - begin, "source_ids": list(ids)}
        records.append(record)
        write_json(ROOT / "review/gpu_preflight_attempts_v2.json", records)
        print(json.dumps(record), flush=True)
        if record["optimizer_update"]:
            assert finite
            successful += 1
        if successful == 3:
            break
    assert successful == 3
    # Evaluate an actual edited validation batch at the original script's full precision.
    val_rows = read_csv(ROOT / "data/validation_edited603.csv")[:8]
    val = torch.utils.data.DataLoader(ManifestDataset(val_rows), batch_size=8)
    model.eval()
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for x, y, _ in val:
            assert torch.isfinite(criterion(logits_only(model, x.cuda()), y.cuda()))
    torch.cuda.synchronize()
    eval_seconds = time.perf_counter() - start
    median_seconds = statistics.median([r["seconds"] for r in records if r["optimizer_update"]][-2:])
    estimate = (median_seconds * 684 + eval_seconds * 76) * 100 / 3600
    report = {"status": "PASS", "time": now(), "gpu": torch.cuda.get_device_name(),
              "batch_size": 8, "trial_actual_updates": 3, "trial_weights_discarded": True,
              "formal_training_updates": 0, "current_preflight_AMP_skips": len(records) - successful,
              "previous_failed_preflight_attempts": 1, "previous_preflight_actual_updates": 0,
              "previous_preflight_AMP_skips": 1,
              "peak_reserved_MiB": torch.cuda.max_memory_reserved() / 2**20,
              "median_trial_batch_seconds": median_seconds, "validation_batch_seconds": eval_seconds,
              "training_batches_per_epoch": 684, "validation_batches_per_epoch": 76,
              "estimated_100_epoch_hours_excluding_load_IO_and_contention": estimate,
              "bound_wall_hours": 24, "records": records,
              "note": "3 timing updates are not part of the fresh formal initialization; measured estimate is not an ETA guarantee"}
    write_json(target, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["cpu", "gpu"])
    args = parser.parse_args()
    try:
        cpu_check() if args.mode == "cpu" else gpu_check()
    except BaseException as error:
        write_json(ROOT / ("review/" + args.mode + "_preflight_failure_v2.json"),
                   {"time": now(), "error": repr(error), "formal_training_updates": 0})
        raise
