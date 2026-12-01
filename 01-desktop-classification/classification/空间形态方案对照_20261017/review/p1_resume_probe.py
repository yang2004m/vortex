"""Opt-in real highres CUDA two-step bitwise checkpoint replay; no formal training."""
from __future__ import annotations
import gc
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"code"))
import numpy as np
import torch
from torch.utils.data import DataLoader
import common
import morphology_model as mm
import run_comparison as runner


def digest(value):
    result = hashlib.sha256()
    def update(item):
        result.update(type(item).__name__.encode()+b"\0")
        if isinstance(item, torch.Tensor):
            data = item.detach().cpu().contiguous()
            result.update(str(data.dtype).encode()+repr(tuple(data.shape)).encode())
            result.update(data.numpy().tobytes())
        elif isinstance(item, np.ndarray):
            result.update(str(item.dtype).encode()+repr(item.shape).encode()+item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=repr):
                update(key); update(item[key])
        elif isinstance(item, (list,tuple)):
            for part in item: update(part)
        else:
            result.update(repr(item).encode())
    update(value)
    return result.hexdigest()


def state_digests(model, optimizer, scheduler, scaler):
    return {"model":digest(model.state_dict()), "optimizer":digest(optimizer.state_dict()),
        "scheduler":digest(scheduler.state_dict()), "scaler":digest(scaler.state_dict()),
        "rng":digest(runner.legacy._rng_state())}


def main():
    begin_sources = common.current_sources()
    config = dict(common.configuration(), microbatch_size=1)
    runner.configure_runtime(config)
    device = torch.device(config["device"])
    if device.type != "cuda":
        raise RuntimeError("This opt-in check requires the released CUDA device")
    rows, data_sha = common.data_manifest()
    selected = [next(row for row in rows if row["split"]=="train" and row["class_id"]==class_id) for class_id in (0,1)]
    dataset = runner.legacy.PairedDataset(selected, True, config["seed"])
    dataset.epoch = 1
    inputs, targets, paths, hashes = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
    counts = np.bincount([row["class_id"] for row in rows if row["split"]=="train"], minlength=2)
    weights = torch.tensor(4380/(2*counts), dtype=torch.float32, device=device)
    directory = ROOT/"checks/p1_resume_probe"/str(time.time_ns())
    directory.mkdir(parents=True)
    journal_path = directory/"journal_step1.pt"
    model = mm.build_model(config["source_checkpoint"], arm="highres", seed=config["seed"], device=device, model_config=config["model_config"])
    model.gradient_checkpointing=True
    model.set_branch_strength(.5).train()
    optimizer, scheduler = runner.optimizer_for(model, config)
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"])
    runner.configure_runtime(config)
    first = runner.training_step(model,"highres",inputs,targets,optimizer,scaler,weights,config,device)
    scheduler.step()
    rng_step1 = runner.legacy._rng_state()
    runner.atomic_save(journal_path,dict(model=model.state_dict(), **model.checkpoint_metadata(),
        optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), rng=rng_step1,
        epoch=0, probe_step=1, actual_training=False))
    checkpoint_sha = common.sha(journal_path)
    expected = runner.training_step(model,"highres",inputs,targets,optimizer,scaler,weights,config,device)
    scheduler.step()
    expected_logits=expected["logits"].cpu().clone()
    expected_digests=state_digests(model,optimizer,scheduler,scaler)
    expected_metrics={key:expected[key] for key in ("ce","auxiliary","gradient_norm","retries")}
    del expected,first,model,optimizer,scheduler,scaler
    gc.collect(); torch.cuda.empty_cache()

    restored, payload = mm.load_checkpoint(journal_path,device=device)
    restored.gradient_checkpointing=True
    restored.train()
    optimizer,scheduler=runner.optimizer_for(restored,config)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    scaler=torch.amp.GradScaler("cuda",enabled=config["amp"])
    scaler.load_state_dict(payload["scaler"])
    runner.legacy._restore_rng(payload["rng"])
    del payload
    actual=runner.training_step(restored,"highres",inputs,targets,optimizer,scaler,weights,config,device)
    scheduler.step()
    actual_digests=state_digests(restored,optimizer,scheduler,scaler)
    actual_metrics={key:actual[key] for key in expected_metrics}
    checks={key:actual_digests[key]==value for key,value in expected_digests.items()}
    checks.update(logits=torch.equal(actual["logits"].cpu(),expected_logits),metrics=actual_metrics==expected_metrics)
    assert all(checks.values()), checks
    end_sources=common.current_sources()
    assert end_sources==begin_sources,"Sources changed during real replay check"
    evidence=dict(status="PASS",at=common.now(),actual_training=False,real_model=True,real_data=True,
        arm="highres",steps_before_save=1,replayed_step=2,batch_size=2,microbatch_size=1,device=str(device),amp=config["amp"],
        strict_load=True,gradient_checkpointing=True,bitwise_checks=checks,expected_state_sha256=expected_digests,actual_state_sha256=actual_digests,
        step2_metrics=actual_metrics,probe_checkpoint=str(journal_path),probe_checkpoint_sha256=checkpoint_sha,
        examples=list(paths),input_sha256=list(hashes),data_sha256=data_sha,
        source_checkpoint_sha256=common.sha(config["source_checkpoint"]),source_sha256=end_sources,
        source_stable_during_check=True,executable=sys.executable)
    common.write_json(ROOT/"checks/p1_resume_probe.json",evidence)
    print(json.dumps({key:evidence[key] for key in ("status","bitwise_checks","step2_metrics","probe_checkpoint_sha256")},ensure_ascii=False,indent=2))
    del actual,restored,optimizer,scheduler,scaler
    gc.collect();torch.cuda.empty_cache()


if __name__=="__main__":
    main()
