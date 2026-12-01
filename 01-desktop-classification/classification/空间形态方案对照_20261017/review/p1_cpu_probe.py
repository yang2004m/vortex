"""Independent P1 CPU execution evidence; output confined to checks/review."""
from __future__ import annotations
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

import torch
import common
import morphology_model as mm
import run_comparison as runner
import test_morphology_model as model_tests


def main():
    begin = common.current_sources()
    command = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "code", "-p", "test_*.py", "-v"]
    process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8")
    log = ROOT / "checks/p1_cpu_unittest.log"
    log.write_text(process.stdout + process.stderr, encoding="utf-8")
    if process.returncode:
        raise RuntimeError(f"CPU unittest failed; see {log}")
    test_count = int(re.search(r"Ran (\d+) tests?", process.stderr).group(1))
    torch.set_num_threads(4)
    original_temporary_directory = tempfile.TemporaryDirectory
    def checks_temporary_directory(*args, **kwargs):
        kwargs["dir"] = ROOT / "checks"
        return original_temporary_directory(*args, **kwargs)
    with mock.patch.object(tempfile, "TemporaryDirectory", checks_temporary_directory):
        units = model_tests.unit_checks()
    source_equivalence = model_tests.source_equivalence()

    config = common.configuration()
    lr_groups = {}
    with mock.patch.object(mm, "_source_module", return_value=SimpleNamespace(build_source_model=model_tests.FakeSource)):
        for arm in config["arms"]:
            model = mm.build_model(arm=arm)
            optimizer, scheduler = runner.optimizer_for(model, config)
            names = {id(parameter): name for name, parameter in model.named_parameters()}
            groups = []
            for group in optimizer.param_groups:
                actual_names = [names[id(parameter)] for parameter in group["params"]]
                is_new = group["group_name"] == "new"
                assert all(name.startswith("morph_") == is_new for name in actual_names)
                expected = config["lr"] * (config["new_parameter_lr_multiplier"] if is_new else 1)
                assert group["lr"] == expected
                groups.append(dict(group_name=group["group_name"], tensors=len(actual_names), initial_lr=expected))
            assert sum(len(group["params"]) for group in optimizer.param_groups) == sum(1 for parameter in model.parameters() if parameter.requires_grad)
            # LambdaLR multiplies both original/new groups by the same fixed
            # cosine schedule, preserving the declared 10:1 ratio.
            for epoch in range(config["epochs"]):
                optimizer.step()
                scheduler.step()
            assert abs(optimizer.param_groups[0]["lr"] - config["lr"]*config["minimum_lr_ratio"]) < 1e-15
            assert abs(optimizer.param_groups[1]["lr"] / optimizer.param_groups[0]["lr"] - config["new_parameter_lr_multiplier"]) < 1e-12
            lr_groups[arm] = dict(groups=groups, final_original_lr=optimizer.param_groups[0]["lr"], final_new_lr=optimizer.param_groups[1]["lr"])

    rows, digest = common.data_manifest()
    train = [row for row in rows if row["split"] == "train"]
    selected = [next(row for row in train if row["class_id"] == class_id) for class_id in (0, 1)]
    legacy = common.legacy_training()
    signatures = []
    for seed in [config["seed"], *config["confirmation_seeds"]]:
        for epoch in (1, 3, 12):
            first = legacy.epoch_order(len(train), seed, epoch)
            second = legacy.epoch_order(len(train), seed, epoch)
            assert first == second and sorted(first) == list(range(len(train)))
            data_a = legacy.PairedDataset(selected, True, seed)
            data_b = legacy.PairedDataset(selected, True, seed)
            data_a.epoch = data_b.epoch = epoch
            rng_before = torch.random.get_rng_state().clone()
            for index in range(len(selected)):
                example_a, example_b = data_a[index], data_b[index]
                assert torch.equal(example_a[0], example_b[0])
                assert example_a[1:] == example_b[1:]
            assert torch.equal(rng_before, torch.random.get_rng_state())
            import hashlib
            signatures.append(dict(seed=seed, epoch=epoch, sample_order_sha256=hashlib.sha256("\n".join(train[index]["relative_path"] for index in first).encode()).hexdigest(), augmentation_schedule_sha256=hashlib.sha256("\n".join(str(legacy._derived_seed(seed, epoch, row["relative_path"])) for row in train).encode()).hexdigest()))
    end = common.current_sources()
    evidence = dict(status="PASS", at=common.now(), executable=sys.executable,
        command=command, unittest_exit_code=process.returncode, cpu_only=True, full_training=False,
        unittest_count=test_count, unittest_log=str(log), unittest_log_sha256=common.sha(log),
        model_unit_checks=units, source_equivalence=source_equivalence, lr_groups=lr_groups,
        sample_augmentation_signatures=signatures, original_split_counts={split:sum(row["split"]==split for row in rows) for split in ("train", "val")},
        data_sha256=digest, source_checkpoint_sha256=common.sha(config["source_checkpoint"]),
        source_sha256=end, sources_stable_during_check=begin==end,
        changed_sources_during_check=[path for path in set(begin)|set(end) if begin.get(path)!=end.get(path)])
    common.write_json(ROOT / "checks/p1_cpu_probe.json", evidence)
    print(json.dumps({key:evidence[key] for key in ("status", "unittest_count", "sources_stable_during_check", "changed_sources_during_check", "data_sha256")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
