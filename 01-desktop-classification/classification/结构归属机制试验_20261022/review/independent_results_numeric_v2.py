"""V2 numeric-only separation after retained v1 CPU/CUDA forward tolerance failure.
All source, ledger, checkpoint and cache metric assertions are unchanged.
CPU forward differences are measured and retained; they are not accepted as zero.
See review/independent_results_numeric_v2_binding.json for exact source lineage.
"""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def state_sha(state):
    h = hashlib.sha256()
    for key in sorted(state):
        a = state[key].detach().cpu().contiguous().numpy()
        h.update(key.encode("utf-8")); h.update(str(a.dtype).encode("ascii"))
        h.update(str(a.shape).encode("ascii")); h.update(a.tobytes())
    return h.hexdigest()


def ratio(n, d):
    return float(n / d) if d else None


def physical_main(prob, d):
    values = []
    for family in range(len(prob)):
        views = []
        for view in range(2):
            out = {}
            mask = d["valid"][family, view] & (d["main_id"][family, view] >= 0)
            for atom in sorted(set(d["main_id"][family, view, mask])):
                pick = mask & (d["main_id"][family, view] == atom)
                weights = d["weight"][family, view, pick].astype(np.float64)
                p = float(np.dot(weights, prob[family, view, pick]) / weights.sum())
                labels = d["target"][family, view, pick]
                assert np.all(labels == labels[0])
                out[int(atom)] = (p, bool(labels[0]))
            views.append(out)
        assert set(views[0]) == set(views[1])
        values.append(views)
    return values


def score(prob, class_logits, d):
    actual = prob >= .5
    truth = d["target"] > .5
    mass = np.asarray(d["weight"], dtype=np.float64) * d["valid"]
    tp = float(np.sum(mass * (actual & truth)))
    fp = float(np.sum(mass * (actual & ~truth)))
    fn = float(np.sum(mass * (~actual & truth)))
    changed, stable = [], []
    for first, second in physical_main(prob, d):
        local_changed, local_stable = [], []
        for atom in first:
            p, t = first[atom]; q, u = second[atom]
            if t != u:
                local_changed.append((p >= .5) == t and (q >= .5) == u)
            else:
                local_stable.append((p >= .5) != (q >= .5))
        changed.append(float(np.mean(local_changed)))
        stable.append(float(np.mean(local_stable)))
    return dict(families=len(prob), views=2 * len(prob), valid_nodes=int(d["valid"].sum()),
                weighted_tp=tp, weighted_fp=fp, weighted_fn=fn,
                membership_precision=ratio(tp, tp + fp), membership_recall=ratio(tp, tp + fn),
                membership_f1=ratio(2 * tp, 2 * tp + fp + fn), membership_iou=ratio(tp, tp + fp + fn),
                class_accuracy=float(np.mean((class_logits >= 0) == (d["cls"] > .5))),
                changed_main_joint_accuracy=float(np.mean(changed)),
                stable_main_disagreement=float(np.mean(stable)))


def main():
    started = time.time()
    result_dir = ROOT / "results"
    status = read(result_dir / "pipeline_status.json")
    lock = read(result_dir / "study_lock.json")
    assert status["status"] == "computations_complete_pending_review"
    assert lock["status"] == "released"
    assert status["begun_updates"] == status["committed_updates"] == 9000
    binding = read(result_dir / "binding.json")
    for rel, digest in binding["files"].items():
        path = (ROOT / rel).resolve()
        assert path.is_relative_to(ROOT.resolve()) and sha(path) == digest, rel
    protocol = read(ROOT / "protocol.json")
    assert binding["protocol_sha256"] == sha(ROOT / "protocol.json")
    manifest = read(ROOT / "data/manifest.json")
    data = {}
    for name in manifest["splits"]:
        p = ROOT / "data" / (name + ".npz")
        assert sha(p) == manifest["files"][str(p.relative_to(ROOT))]
        with np.load(p, allow_pickle=False) as z:
            data[name] = {k: z[k] for k in z.files}
    spec = importlib.util.spec_from_file_location("audited_grouping_model", ROOT / "code/model.py")
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    torch.set_num_threads(2)
    events = [json.loads(s) for s in (result_dir / "execution_events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(events) == 18000
    expected_events = []
    initials = {}; all_metrics = {}; receipts = []; forward_max = 0.; metric_max = 0.; cpu_forward_checks = []
    for seed in protocol["train"]["seeds"]:
        rng = np.random.default_rng(seed)
        expected_order = np.stack([rng.permutation(len(data["train"]["x"]))[:16] for _ in range(1000)])
        order_path = result_dir / "orders" / f"seed_{seed}.npy"
        assert np.array_equal(np.load(order_path, allow_pickle=False), expected_order)
        torch.manual_seed(seed)
        init_model = module.GroupingTransformer(protocol["model"]).cpu()
        initials[seed] = state_sha(init_model.state_dict())
        for arm in protocol["train"]["arms"]:
            run = result_dir / "runs" / arm / f"seed_{seed}"
            final_path = run / "final1000.pt"
            meta = read(run / "prediction_metadata.json")
            assert sha(final_path) == meta["checkpoint_sha256"]
            assert sha(run / "test_predictions.npz") == meta["predictions_sha256"]
            assert sha(order_path) == meta["order_sha256"]
            assert meta["data_manifest_sha256"] == sha(ROOT / "data/manifest.json")
            checkpoint = torch.load(final_path, map_location="cpu", weights_only=False)
            assert checkpoint["step"] == 1000 and checkpoint["seed"] == seed and checkpoint["arm"] == arm
            assert checkpoint["initial_state_sha256"] == initials[seed] == meta["initial_state_sha256"]
            assert checkpoint["final_state_sha256"] == state_sha(checkpoint["model"]) == meta["final_state_sha256"]
            model = module.GroupingTransformer(protocol["model"]).cpu().eval()
            model.load_state_dict(checkpoint["model"], strict=True)
            assert state_sha(model.state_dict()) == meta["final_state_sha256"]
            with (run / "loss_history.csv").open(encoding="utf-8", newline="") as f:
                losses = list(csv.DictReader(f))
            assert [int(r["step"]) for r in losses] == list(range(1, 1001))
            assert all(np.isfinite(float(v)) for r in losses for k, v in r.items() if k != "step")
            for step, indices in enumerate(expected_order, 1):
                expected_events.extend([("optimizer_step_begin", arm, seed, step, indices.tolist()),
                                        ("optimizer_step_commit", arm, seed, step, None)])
            reported = read(run / "metrics.json")
            recomputed = {}
            with np.load(run / "test_predictions.npz", allow_pickle=False) as predictions:
                for name, d in data.items():
                    z = predictions[name + "__member_logits"]
                    p = predictions[name + "__member_prob"]
                    c = predictions[name + "__class_logits"]
                    assert z.shape == p.shape == d["target"].shape and c.shape == d["cls"].shape
                    assert np.isfinite(z).all() and np.isfinite(p).all() and np.isfinite(c).all()
                    assert np.all((p >= 0) & (p <= 1))
                    sigmoid = 1. / (1. + np.exp(-np.asarray(z, np.float64)))
                    assert np.max(abs(sigmoid - p)) < 2e-7
                    marked = d["valid"] & (d["x"][..., 24] > .5)
                    assert np.array_equal(z[marked].reshape(c.shape), c)
                    r = score(p, c, d)
                    for k, value in r.items():
                        expected = reported[name][k]
                        if value is None:
                            assert expected is None
                        else:
                            delta = abs(value - expected)
                            assert delta < 1e-8, (arm, seed, name, k, value, expected)
                            metric_max = max(metric_max, delta)
                    recomputed[name] = r
                    with torch.no_grad():
                        check = model(torch.from_numpy(d["x"][:1].copy()), torch.from_numpy(d["valid"][:1].copy()))
                    delta = max(float(np.max(abs(check["member_logits"].numpy() - z[:1]))),
                                float(np.max(abs(check["class_logits"].numpy() - c[:1]))))
                    cpu_prob = check["member_logits"].sigmoid().numpy()
                    cache_prob = p[:1]
                    member_flips = int(np.sum(((cpu_prob >= .5) != (cache_prob >= .5)) & d["valid"][:1]))
                    class_flips = int(np.sum((check["class_logits"].numpy() >= 0) != (c[:1] >= 0)))
                    cpu_forward_checks.append(dict(arm=arm, seed=seed, split=name,
                        max_absolute_logit_difference=delta, original_1e4_absolute_assertion_passed=delta < 1e-4,
                        max_absolute_probability_difference=float(np.max(abs(cpu_prob-cache_prob))),
                        member_decision_flips=member_flips, class_decision_flips=class_flips))
                    forward_max = max(forward_max, delta)
            all_metrics[f"{arm}_seed{seed}"] = recomputed
            receipts.append(dict(arm=arm, seed=seed, checkpoint_sha256=sha(final_path),
                                 predictions_sha256=sha(run / "test_predictions.npz"),
                                 full_state_sha256=meta["final_state_sha256"], strict_reload=True))
    assert len(expected_events) == len(events)
    for got, want in zip(events, expected_events):
        assert (got["event"], got["arm"], got["seed"], got["step"], got.get("family_indices")) == want
    differences = {}
    for name in data:
        differences[name] = []
        for seed in protocol["train"]["seeds"]:
            b, c = all_metrics[f"B_seed{seed}"][name], all_metrics[f"C_seed{seed}"][name]
            differences[name].append(dict(seed=seed,
                changed_main_joint_accuracy_C_minus_B=c["changed_main_joint_accuracy"] - b["changed_main_joint_accuracy"],
                membership_f1_C_minus_B=c["membership_f1"] - b["membership_f1"]))
    output = dict(status="PASS_EXACT_CACHE_ARITHMETIC_CPU_FORWARD_DISCREPANCY_RETAINED", scope="Independent full source/ledger/final/cache arithmetic audit; original cross-device forward tolerance is recorded separately and is NOT waived",
                  protocol_sha256=sha(ROOT / "protocol.json"), binding_sha256=sha(result_dir / "binding.json"),
                  audit_script_sha256=sha(__file__), optimizer_updates_by_auditor=0,
                  verified_actual_training_updates=9000, verified_finals=receipts,
                  scored_split_run_records=len(all_metrics) * len(data), cached_metrics_max_absolute_difference=metric_max,
                  CPU_final_forward_sample="first family, both views, every split and final; not full inference replay",
                  CPU_final_forward_max_absolute_error=forward_max,
                  CPU_forward_checks=cpu_forward_checks,
                  original_CPU_forward_tolerance=1e-4,
                  original_CPU_forward_assertion_passed=all(r["original_1e4_absolute_assertion_passed"] for r in cpu_forward_checks),
                  original_failed_audit_receipt="review/independent_results_audit_failure_v1.json",
                  scope_limitation="This v2 PASS applies to exact source/ledger/checkpoint/cache arithmetic only. Same-device forward reproducibility requires a separate receipt; cross-device numerical identity is not asserted.",
                  independent_metrics=all_metrics, C_minus_B=differences,
                  elapsed_seconds=time.time() - started)
    destination = ROOT / "review/independent_results_numeric_v2.json"
    assert not destination.exists(), "Do not overwrite an earlier audit."
    destination.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in output.items() if k not in ("independent_metrics", "verified_finals")}, indent=2))


if __name__ == "__main__":
    main()
