"""Exercise the actual runner journal recovery with synthetic CPU fault injection.

No production training directory, original image or checkpoint is written.
The two synthetic epochs use one effective batch each and a three-feature model.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset
import common
import morphology_model as mm
import run_comparison as runner


class TinyModel(nn.Module):
    def __init__(self, seed=2026):
        super().__init__()
        self.linear = nn.Linear(3, 2)
        self.register_buffer("training_calls", torch.zeros((), dtype=torch.int64))
        self.branch_strength = 0.0
        self.shared_initial_state_sha256 = "synthetic_shared"
        self.seed = seed
    def set_branch_strength(self, value):
        self.branch_strength = float(value)
        return self
    def forward_bundle(self, inputs, return_maps=False):
        if self.training:
            self.training_calls += 1
        return {"logits": self.linear(inputs)}
    def checkpoint_metadata(self):
        return dict(format_version="synthetic-p1", arm="baseline", model_config={}, branch_strength=self.branch_strength,
            source_checkpoint_sha256="synthetic_source", source_checkpoint_epoch=96,
            shared_initial_state_sha256=self.shared_initial_state_sha256, seed=self.seed)


class TinyDataset(Dataset):
    def __init__(self, rows, train=False, seed=2026):
        self.rows = sorted(rows, key=lambda row: row["relative_path"])
        self.epoch = 1
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, index):
        row = self.rows[index]
        value = torch.tensor([index % 3, index % 7, index % 11], dtype=torch.float32) / 11
        return value, row["class_id"], row["relative_path"], row["sha256"]


def tiny_build(checkpoint=None, arm="baseline", seed=2026, device="cpu", model_config=None):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return TinyModel(seed).to(device)


def tiny_load(path, device="cpu"):
    saved = runner.load_torch(path)
    model = tiny_build(seed=saved["seed"], device=device)
    model.load_state_dict(saved["model"], strict=True)
    model.set_branch_strength(saved["branch_strength"])
    return model.eval(), saved


def tiny_evaluate(model, loader, device, weights, return_predictions):
    correct = 885 + int(model.training_calls)
    metrics = dict(correct=correct, accuracy=correct/1095, f1=.5, loss=.7)
    return metrics, [dict(id="synthetic", pred_cls=1)] if return_predictions else []


def equal_nested(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, np.ndarray):
        return isinstance(right, np.ndarray) and np.array_equal(left, right)
    if isinstance(left, dict):
        return set(left)==set(right) and all(equal_nested(left[key], right[key]) for key in left)
    if isinstance(left, (list, tuple)):
        return type(left)==type(right) and len(left)==len(right) and all(equal_nested(a,b) for a,b in zip(left,right))
    return left == right


def main():
    config = dict(common.configuration(), epochs=2, batch_size=4380, microbatch_size=2000, amp=False, device="cpu")
    binding = dict(data_sha256="synthetic_no_real_inputs", source_sha256={})
    rows = [dict(split=split, class_id=index%2, relative_path=f"{split}/{index:05d}.synthetic", sha256="0"*64)
            for split,count in (("train",4380),("val",1095)) for index in range(count)]
    base = ROOT / "checks/p1_transaction_sandbox"
    # Unique directories preserve every execution's failure evidence.
    import time
    run = base / str(time.time_ns())
    uninterrupted, interrupted = run/"uninterrupted", run/"interrupted"
    uninterrupted.mkdir(parents=True); interrupted.mkdir(parents=True)
    original_save = runner.atomic_save
    injection = {"raised": False}
    def fail_between_journal_and_best(path, payload):
        if Path(path).name == "best.pt" and payload["epoch"] == 1 and not injection["raised"]:
            injection["raised"] = True
            raise RuntimeError("P1_INJECTED_CRASH_AFTER_LATEST_BEFORE_BEST")
        return original_save(path, payload)
    with mock.patch.object(runner, "configuration", return_value=config), \
         mock.patch.object(runner, "verify_binding", return_value=(binding,None)), \
         mock.patch.object(runner.legacy, "PairedDataset", TinyDataset), \
         mock.patch.object(runner.legacy, "evaluate_model", tiny_evaluate), \
         mock.patch.object(mm, "build_model", tiny_build), \
         mock.patch.object(mm, "load_checkpoint", tiny_load):
        with mock.patch.object(runner, "ROOT", uninterrupted):
            expected_status = runner.train_arm("baseline", rows, binding)
        with mock.patch.object(runner, "ROOT", interrupted), mock.patch.object(runner, "atomic_save", fail_between_journal_and_best):
            try:
                runner.train_arm("baseline", rows, binding)
            except RuntimeError as error:
                assert str(error) == "P1_INJECTED_CRASH_AFTER_LATEST_BEFORE_BEST"
            else:
                raise AssertionError("Fault injection did not interrupt")
        partial = interrupted/"results/training/screen/baseline/seed_2026"
        assert runner.load_torch(partial/"latest.pt")["epoch"] == 1
        assert runner.load_torch(partial/"best.pt")["epoch"] == 0
        with mock.patch.object(runner, "ROOT", interrupted):
            actual_status = runner.train_arm("baseline", rows, binding)
            # Re-entering a completed run must validate both hashes and return
            # its completed status without taking another optimizer step.
            before_sha = common.sha(partial/"latest.pt")
            repeated_status = runner.train_arm("baseline", rows, binding)
            assert actual_status == repeated_status
            assert common.sha(partial/"latest.pt") == before_sha
    expected = runner.load_torch(uninterrupted/"results/training/screen/baseline/seed_2026/latest.pt")
    actual = runner.load_torch(partial/"latest.pt")
    fields = ["model", "optimizer", "scheduler", "scaler", "rng", "best_snapshot", "best_correct", "best_epoch", "epoch", "total_amp_retries"]
    results = {key:bool(equal_nested(actual[key], expected[key])) for key in fields}
    assert all(results.values()), results
    assert actual_status["completed_epoch"] == expected_status["completed_epoch"] == 2
    assert actual_status["best_epoch"] == expected_status["best_epoch"] == 2
    assert len(list(partial.glob("best_interrupted_*.pt"))) == 1
    evidence = dict(status="PASS", at=common.now(), cpu_only=True, synthetic_model=True, actual_training=False,
        purpose="actual train_arm journal fault injection and completed re-entry; not a scientific training run",
        output_root=str(run), crash="after epoch1 latest commit before best commit", exact_replay_fields=results,
        best_interrupted_preserved=True, repaired_best=True, resumed_completed_epoch=2,
        repeated_completed_run_unchanged=True,
        latest_sha256=common.sha(partial/"latest.pt"), best_sha256=common.sha(partial/"best.pt"), final_sha256=common.sha(partial/"final.pt"),
        source_sha256=common.current_sources())
    common.write_json(ROOT/"checks/p1_transaction_probe.json", evidence)
    print(json.dumps(evidence, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
