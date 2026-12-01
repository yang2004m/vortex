"""Fixed geometry-replay contrast. All outputs stay inside this new root.

The historical, already audited G1 ordinary fine-tuning runs are reused as
controls. Only nine replay runs are optimized. Held-out real data never enters
training or model/threshold selection. This is exploratory historical CV.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
ROOT = Path(__file__).absolute().parent.parent
BRIDGE = ROOT.parent / "形态到极光定位桥梁_20261018"
RETENTION = ROOT.parent / "几何知识保留诊断_20261019"
sys.path.insert(0, str(BRIDGE / "code"))
import transfer_engine as engine
import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from snapshots.losses import loss_normalizers, supervised_loss, detection_targets
from snapshots.runtime import (ProcessLock, atomic_checkpoint, atomic_json, model_state_hash,
                               read_json, restore_rng, rng_state, seed_all, sha256, utc_now)

EXPECTED_CV_BINDING = "d594a9a511a9025db6abd6669ec25ea0fabe4502183229cee914fd2d40f5a44a"
EXPECTED_ENGINE = "d146f7b992911c9cdc5db77022490cd40e111ce95fe9a1513b781aa5706101d9"
SOURCE_SHA = "79e8d0e3460b8ca77fce9103a743bceb391b6456a19c8e4dde4eaae3f8115b6a"
SEEDS = (26, 42, 2026)
STEPS = 600
SCOPE = ("Exploratory historical date-group OOF, 39 positive images/45 provided boxes; "
         "same previously viewed cases and fixed source checkpoint. Repeated workflow "
         "decisions may overfit these cases. Not fresh blind data, independent physical "
         "events, expert verification, or deployment-negative evaluation.")


def read(path):
    return read_json(path)


def entry(path):
    path = Path(path).absolute()
    return dict(path=str(path), sha256=sha256(path), bytes=path.stat().st_size)


def verify_entry(item):
    path = Path(item["path"])
    if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
        raise RuntimeError("Input/transaction signature changed: " + str(path))


def commit(path, payload):
    path = Path(path)
    if path.exists():
        old = read(path)
        if old.get("payload") != payload or old.get("payload_sha256") != engine.digest_object(payload):
            raise RuntimeError("Immutable transaction differs: " + str(path))
    else:
        atomic_json(path, dict(created_utc=utc_now(), payload_sha256=engine.digest_object(payload), payload=payload))
    return sha256(path)


def status(state, **kwargs):
    value = dict(state=state, updated_utc=utc_now(), formal_budget=5400, **kwargs)
    atomic_json(ROOT / "results/pipeline_status.json", value)
    print(json.dumps(value, ensure_ascii=False), flush=True)


def base_protocol():
    return read(BRIDGE / "protocol.json")


def source_arm():
    return next(a for a in base_protocol()["arms"] if a["name"] == "geometry_pretrained")


def init():
    if (ROOT / "results/binding.json").exists():
        raise RuntimeError("Already frozen; init is forbidden")
    cfg = dict(schema_version=1, hypothesis="Synthetic geometry replay may preserve curve/direction semantics during real-box adaptation and improve held-out real localization.",
               source=source_arm(), comparison="geometry_replay versus reused historical geometry_pretrained ordinary G1 fine-tuning",
               parent_root=str(BRIDGE), parent_cv_binding_sha256=EXPECTED_CV_BINDING,
               folds=3, seeds=list(SEEDS), steps=STEPS, real_batch=4, real_microbatch=2,
               aux_batch=2, aux_microbatch=2, geometry_weight=1., learning_rate=.0001, weight_decay=.01,
               encoder_frozen=True, precision="float32; no AMP or gradient clipping", augmentation="none",
               real_objective="Same full-real-batch normalized center focal + 10*normalized wh L1 + offset smooth L1 as old G1 control",
               aux_objective="Balanced foreground/background soft BCE (mean over present classes) plus valid-only axial 1-dot loss; normalized across full auxiliary batch; NO synthetic detection loss",
               total_objective="real_detection + 1.0*(aux_curve + aux_axial)",
               synthetic=dict(split="train", target_family="log_spiral", base_seed="fine-tuning seed", logical_index="2*(one-based optimizer step - 1)+aux index", generator_changed=False,
                              same_per_seed_cache_across_folds=True, images_per_seed=1200),
               selection=dict(checkpoint="fixed final600", score_threshold=.3, nms_iou=.3, strict_iou_greater_than=.5, topk=10, choose_variant=False, threshold_search=False, early_stopping=False),
               controls=dict(reuse_runs=9, retrain=False, same_source=True, real_batch_order_verified_against_control_history=True),
               budget=dict(formal_new_runs=9, formal_new_updates=5400, preflight_updates="small synthetic-only checks, separately logged", additional_synthetic_images_per_update=2,
                           equal_optimizer_and_real_image_budget=True, equal_FLOPs=False, no_automatic_third_round=True),
               evaluation=dict(real="Each seed pools TP/FP/FN over all 39 OOF cases; never average fold F1 as pooled F1", retention="Same 256 synthetic arch_spiral validation cases as completed retention diagnostic; purely descriptive, no selection",
                               scope=SCOPE, real_negatives_available=False, new_human_curve_targets=False),
               preflight_review="Local executable checks built on previously independently audited components; not a new independent human/agent P1 review",
               user_authorization="User allowed date-group CV on historical39 and explicitly authorized GPU training; originals immutable")
    for relative, payload in (("protocol.json", cfg),):
        target = ROOT / relative
        if target.exists() and read(target) != payload:
            raise RuntimeError("Existing protocol differs")
        if not target.exists():
            atomic_json(target, payload)
    for old, new in ((BRIDGE / "data/legacy39.json", ROOT / "data/legacy39.json"),
                     (BRIDGE / "review/legacy39_authorization.json", ROOT / "review/legacy39_authorization.json")):
        if new.exists():
            assert sha256(old) == sha256(new)
        else:
            new.write_bytes(old.read_bytes())
    atomic_json(ROOT / "review/work_status.json", dict(state="implementation_and_preflight", updated_utc=utc_now(), formal_updates_started=0, scope=SCOPE))


def records():
    rs = read(ROOT / "data/legacy39.json")["records"]
    assert len(rs) == 39 and sum(len(r["boxes"]) for r in rs) == 45
    assert len({r["group_id"] for r in rs}) == 28
    for group in {r["group_id"] for r in rs}:
        assert len({r["fold"] for r in rs if r["group_id"] == group}) == 1
    for fold, count in enumerate((13, 12, 14)):
        test = [r for r in rs if r["fold"] == fold]
        train = [r for r in rs if r["fold"] != fold]
        assert len(test) == count and sum(len(r["boxes"]) for r in test) == 15
        assert not {r["group_id"] for r in test} & {r["group_id"] for r in train}
    return rs


def old_dir(fold, seed):
    return BRIDGE / f"results/legacy39_cv/fold_{fold}/seed_{seed}"


def cache_batch(seed, step, cache_index=None):
    path = ROOT / f"cache/seed_{seed}/step_{step:06d}.npz"
    if cache_index is not None:
        verify_entry(cache_index[(seed, step)])
    with np.load(path, allow_pickle=False) as archive:
        b = {key: torch.from_numpy(archive[key].copy()) for key in ("image", "curve", "tangent", "tangent_valid")}
        metadata = json.loads(str(archive["metadata"]))
    assert metadata["seed"] == seed and metadata["step"] == step
    assert b["image"].shape == (2, 3, 224, 224)
    assert all(torch.isfinite(v).all() for v in b.values())
    return b


def family_sampler():
    old = Path(base_protocol()["source_assets"]).parent
    sys.path.append(str(old / "code"))
    from data_io import family_sample
    return family_sample


def prepare():
    if (ROOT / "results/binding.json").exists():
        raise RuntimeError("Preparation cannot modify frozen inputs")
    cfg = read(ROOT / "protocol.json")
    assert sha256(BRIDGE / "results/legacy39_cv/binding.json") == EXPECTED_CV_BINDING
    assert sha256(BRIDGE / "code/transfer_engine.py") == EXPECTED_ENGINE
    assert read(BRIDGE / "review/final_acceptance.json")["status"] == "complete"
    assert source_arm()["sha256"] == SOURCE_SHA and sha256(source_arm()["checkpoint"]) == SOURCE_SHA
    rs = records()
    for r in rs:
        assert sha256(r["path"]) == r["sha256"]
        detection_targets([engine.scale_boxes(r["boxes"], r["width"], r["height"])])
    sampler = family_sampler()
    cached = []
    for seed in SEEDS:
        for step in range(1, STEPS + 1):
            samples = [sampler(2*(step-1)+i, "train", seed, "log_spiral") for i in range(2)]
            arrays = {key: np.stack([s[key] for s in samples]) for key in ("image", "curve", "tangent", "tangent_valid")}
            assert all(np.isfinite(a).all() for a in arrays.values())
            metadata = dict(seed=seed, step=step, split="train", target_family="log_spiral", sample_metadata=[s["meta"] for s in samples])
            path = ROOT / f"cache/seed_{seed}/step_{step:06d}.npz"
            if path.exists():
                with np.load(path, allow_pickle=False) as z:
                    assert json.loads(str(z["metadata"])) == metadata
                    assert all(np.array_equal(z[k], a) for k, a in arrays.items()), "Existing unbound cache differs"
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                temp = path.with_name(path.name + ".tmp-" + str(os.getpid()))
                with temp.open("wb") as stream:
                    np.savez_compressed(stream, **arrays, metadata=json.dumps(metadata, sort_keys=True))
                os.replace(temp, path)
            cached.append(dict(seed=seed, step=step, **entry(path)))
            if step % 100 == 0:
                print(json.dumps(dict(preparing_seed=seed, cache_batches=step, total=600)), flush=True)
    atomic_json(ROOT / "data/cache_manifest.json", dict(records=cached, batches=1800, distinct_images=3600, target_semantics="Original programmatic curve and unoriented direction truth, not human aurora labels", generator_unchanged=True))
    refs = []
    for fold in range(3):
        for seed in SEEDS:
            directory = old_dir(fold, seed)
            lock = read(directory / "final_lock.json")["payload"]
            final = next(f for f in lock["finals"] if f["arm"] == "geometry_pretrained")
            assert final["source_sha256"] == SOURCE_SHA and final["completed_optimizer_steps"] == 600
            assert sha256(final["path"]) == final["sha256"]
            refs.append(dict(fold=fold, seed=seed, final=final, final_lock=entry(directory / "final_lock.json"),
                             resume_index=entry(directory / "checkpoints/geometry_pretrained/resume.json"),
                             evaluation_complete=entry(directory / "evaluation/test/geometry_pretrained/complete.json"),
                             evaluation_summary=entry(directory / "evaluation/test/geometry_pretrained/summary.json")))
    atomic_json(ROOT / "data/control_references.json", dict(runs=refs, controls_retrained=False, base_protocol=cfg["controls"]))


def geometry_normalizers(batch):
    curve = batch["curve"]
    return dict(foreground=float(curve.ge(.5).sum()), background=float(curve.lt(.5).sum()), valid=float(batch["tangent_valid"].sum()))


def geometry_loss(output, batch, denominators):
    device = output["curve_logits"].device
    curve, tangent, valid = (batch[k].to(device=device, dtype=torch.float32) for k in ("curve", "tangent", "tangent_valid"))
    for tensor, channels in ((curve, 1), (tangent, 2), (valid, 1)):
        assert tensor.shape == (len(batch["image"]), channels, 56, 56) and torch.isfinite(tensor).all()
    assert 0 <= float(curve.min()) <= float(curve.max()) <= 1
    assert 0 <= float(valid.min()) <= float(valid.max()) <= 1
    assert not (((tangent.square().sum(1, keepdim=True).sqrt()-1).abs()*valid) > .01).any()
    fg = curve.ge(.5).float()
    bce = F.binary_cross_entropy_with_logits(output["curve_logits"].float(), curve, reduction="none")
    nf, nb, nv = (denominators[k] for k in ("foreground", "background", "valid"))
    assert nf >= float(fg.sum()) and nb >= float((1-fg).sum()) and nv >= float(valid.sum())
    present = float(nf > 0) + float(nb > 0)
    curve_loss = ((bce*fg).sum()/max(1., nf) + (bce*(1-fg)).sum()/max(1., nb))/max(1., present)
    cosine = (output["tangent"].float()*tangent).sum(1, keepdim=True).clamp(-1, 1)
    direction_loss = ((1-cosine)*valid).sum()/max(1., nv)
    total = curve_loss + direction_loss
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite auxiliary geometry loss")
    return total, dict(aux_curve=float(curve_loss.detach()), aux_axial=float(direction_loss.detach()))


def update(model, optimizer, real, aux, device, weight=1., aux_microbatch=2):
    optimizer.zero_grad(set_to_none=True)
    model.train()
    den = loss_normalizers(real, geometry_weight=0.)
    aggregate = {}
    for start in range(0, len(real["image"]), 2):
        piece = {k: v[start:start+2] for k, v in real.items()}
        piece["loss_normalizers"] = den
        out = model(piece["image"].to(device))
        loss, measured = supervised_loss(out, piece, geometry_weight=0.)
        loss.backward()
        for key, value in measured.items():
            aggregate[key] = aggregate.get(key, 0.) + value
    aggregate["real_detection_loss"] = aggregate["loss"]
    if weight:
        aux_den = geometry_normalizers(aux)
        for start in range(0, len(aux["image"]), aux_microbatch):
            piece = {k: v[start:start+aux_microbatch] for k, v in aux.items()}
            out = model(piece["image"].to(device))
            loss, measured = geometry_loss(out, piece, aux_den)
            (weight*loss).backward()
            aggregate["loss"] += weight*float(loss.detach())
            for key, value in measured.items():
                aggregate[key] = aggregate.get(key, 0.) + value
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad):
        raise FloatingPointError("Nonfinite gradients; optimizer step refused")
    if any(p.grad is not None for p in model.encoder.parameters()):
        raise RuntimeError("Frozen encoder got gradients")
    optimizer.step()
    if not all(math.isfinite(float(v)) for v in aggregate.values()):
        raise FloatingPointError("Nonfinite training history")
    return aggregate


def frozen_paths():
    paths = list((ROOT / "code").glob("*.py")) + list((ROOT / "data").glob("*.json"))
    paths += list(ROOT.glob("*.md"))
    paths += [ROOT / "protocol.json", ROOT / "review/legacy39_authorization.json", ROOT / "review/preflight.json"]
    return sorted(paths, key=str)


def dependent_paths():
    old = Path(base_protocol()["source_assets"]).parent
    paths = {BRIDGE / p for p in ("protocol.json", "protocol_cv.json", "data/legacy39.json", "review/legacy39_authorization.json", "results/legacy39_cv/binding.json", "review/final_acceptance.json", "review/cv_result_audit.json")}
    paths |= set((BRIDGE / "code").glob("*.py")) | set((BRIDGE / "snapshots").glob("*.py")) | set((old / "code").glob("*.py"))
    paths.add(Path(source_arm()["checkpoint"]))
    teacher = read(old / "assets/teacher_asset_manifest.json")
    paths.add(old / "assets/teacher_asset_manifest.json")
    paths |= {old / "assets" / f["path"] for f in teacher["files"]}
    for r in records():
        paths.add(Path(r["path"]))
    for run in read(ROOT / "data/control_references.json")["runs"]:
        paths.add(Path(run["final"]["path"]))
        for key in ("final_lock", "resume_index", "evaluation_complete", "evaluation_summary"):
            verify_entry(run[key]); paths.add(Path(run[key]["path"]))
        complete = read(run["evaluation_complete"]["path"])
        for file in complete["files"]:
            verify_entry(file); paths.add(Path(file["path"]))
    validation = old / "results/synthetic_evaluation/validation/manifest.json"
    paths.add(validation)
    paths |= {Path(r["path"]) for r in read(validation)["records"]}
    paths |= {RETENTION / "results/summary.json", RETENTION / "results/numeric_check.json", RETENTION / "results/binding.json"}
    return sorted(paths, key=str)


def bind():
    check = read(ROOT / "review/preflight.json")
    assert check["status"] == "PASS" and check["formal_updates"] == 0
    assert sha256(ROOT / "code/replay_experiment.py") == check["runner_sha256"]
    assert sha256(ROOT / "protocol.json") == check["protocol_sha256"]
    assert sha256(ROOT / "code/preflight.py") == check["preflight_source_sha256"]
    payload = dict(root=str(ROOT), protocol=read(ROOT / "protocol.json"),
                   files=[entry(p) for p in frozen_paths()], dependencies=[entry(p) for p in dependent_paths()],
                   cache_manifest_sha256=sha256(ROOT / "data/cache_manifest.json"),
                   runtime=dict(python=sys.version, executable=sys.executable, torch=torch.__version__, numpy=np.__version__, cuda=torch.version.cuda, device=torch.cuda.get_device_name(0)),
                   frozen_file_set=[str(p.relative_to(ROOT)) for p in frozen_paths()])
    return commit(ROOT / "results/binding.json", payload)


def verify_binding(include_cache=True):
    target = ROOT / "results/binding.json"
    bound = read(target)
    assert bound["payload_sha256"] == engine.digest_object(bound["payload"])
    value = bound["payload"]
    assert value["root"] == str(ROOT)
    assert value["frozen_file_set"] == [str(p.relative_to(ROOT)) for p in frozen_paths()]
    for item in value["files"] + value["dependencies"]:
        verify_entry(item)
    if include_cache:
        for item in read(ROOT / "data/cache_manifest.json")["records"]:
            verify_entry(item)
    return sha256(target)


def run_training(fold, seed, cache_index, binding_sha, device):
    directory = ROOT / f"results/runs/fold_{fold}/seed_{seed}"
    cp = directory / "checkpoints"
    cp.mkdir(parents=True, exist_ok=True)
    index = engine.verify_checkpoint_index(cp)
    train = [r for r in records() if r["fold"] != fold]
    control = next(r for r in read(ROOT / "data/control_references.json")["runs"] if r["fold"] == fold and r["seed"] == seed)
    saved_control = torch.load(control["final"]["path"], map_location="cpu", weights_only=False)
    control_history = saved_control["history"]
    assert saved_control["source_sha256"] == SOURCE_SHA and saved_control["completed_optimizer_steps"] == 600
    seed_all(seed)
    model = engine.new_model(source_arm(), base_protocol(), device)
    initial_state = model_state_hash(model)
    encoder_state = model_state_hash(model.encoder)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0001, weight_decay=.01)
    seed_all(seed)
    assert saved_control["training"]["seed"] == seed
    assert saved_control["training"]["effective_batch"] == 4 and saved_control["training"]["microbatch"] == 2
    assert saved_control["training"]["learning_rate"] == .0001
    del saved_control
    history, start = [], 0

    def validate(saved):
        assert saved["binding_sha256"] == binding_sha and saved["arm"] == "geometry_replay"
        assert saved["fold"] == fold and saved["seed"] == seed and saved["source_sha256"] == SOURCE_SHA
        assert saved["initial_model_state_sha256"] == initial_state and saved["formal_training"] is True
        assert saved["training"] == read(ROOT / "protocol.json") and saved["device"] == str(device)
        assert len(saved["history"]) == saved["completed_optimizer_steps"] <= 600
        for step, row in enumerate(saved["history"], 1):
            expected = [r["id"] for r in engine.batch_records(train, seed, step, 4)]
            assert row["step"] == step and row["sample_ids"] == control_history[step-1]["sample_ids"] == expected
            assert row["aux_cache_sha256"] == cache_index[(seed, step)]["sha256"]
            assert all(math.isfinite(float(row[k])) for k in ("loss", "real_detection_loss", "aux_curve", "aux_axial"))

    if index["checkpoints"]:
        saved = torch.load(cp / index["checkpoints"][-1]["file"], map_location="cpu", weights_only=False)
        validate(saved)
        model.load_state_dict(saved["model"], strict=True)
        assert model_state_hash(model) == saved["model_state_sha256"]
        optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"])
        history, start = saved["history"], saved["completed_optimizer_steps"]
        del saved
    clock_start = time.perf_counter()
    for step in range(start+1, STEPS+1):
        batch = engine.batch_records(train, seed, step, 4)
        assert [r["id"] for r in batch] == control_history[step-1]["sample_ids"]
        metrics = update(model, optimizer, engine.make_batch(batch), cache_batch(seed, step, cache_index), device)
        history.append(dict(step=step, sample_ids=[r["id"] for r in batch], aux_cache_sha256=cache_index[(seed, step)]["sha256"], **metrics))
        if step % 100 == 0:
            status("training", fold=fold, seed=seed, run_step=step, elapsed_run_seconds=time.perf_counter()-clock_start,
                   metrics=metrics, binding_sha256=binding_sha)
            atomic_json(directory / "run_status.json", dict(state="training", step=step, total=600, updated_utc=utc_now(), metrics=metrics))
        if step % 300 == 0:
            assert model_state_hash(model.encoder) == encoder_state
            saved = dict(schema_version=1, formal_training=True, arm="geometry_replay", fold=fold, seed=seed,
                         source_sha256=SOURCE_SHA, binding_sha256=binding_sha, training=read(ROOT / "protocol.json"),
                         device=str(device), completed_optimizer_steps=step, model=model.state_dict(), optimizer=optimizer.state_dict(), rng=rng_state(),
                         history=history, initial_model_state_sha256=initial_state, model_state_sha256=model_state_hash(model), encoder_sha256=encoder_state,
                         created_utc=utc_now(), scheduler=None, amp_scaler=None)
            engine.save_checkpoint_once(cp, saved, index)
    if not (cp / "final.pt").exists():
        # The last immutable step file is authoritative; copying its bytes also
        # makes a partial final materialization recoverable without serialization drift.
        assert index["checkpoints"][-1]["step"] == 600
        source = cp / index["checkpoints"][-1]["file"]
        temp = cp / ("final.pt.tmp-" + str(os.getpid()))
        temp.write_bytes(source.read_bytes())
        os.replace(temp, cp / "final.pt")
    expected_final_sha = index["checkpoints"][-1]["sha256"]
    assert sha256(cp / "final.pt") == expected_final_sha
    if "final" in index:
        assert index["final"]["sha256"] == expected_final_sha
    else:
        index["final"] = dict(sha256=expected_final_sha, step=600)
        atomic_json(cp / "resume.json", index)
    final = torch.load(cp / "final.pt", map_location="cpu", weights_only=False)
    validate(final)
    assert final["completed_optimizer_steps"] == 600
    model.load_state_dict(final["model"], strict=True)
    assert model_state_hash(model) == final["model_state_sha256"] and model_state_hash(model.encoder) == encoder_state
    result = dict(fold=fold, seed=seed, arm="geometry_replay", **entry(cp / "final.pt"), completed_optimizer_steps=600,
                  model_state_sha256=final["model_state_sha256"], initial_model_state_sha256=initial_state, encoder_unchanged=True,
                  real_batch_order_equal_all600=True, control_final_sha256=control["final"]["sha256"])
    commit(directory / "final_lock.json", dict(binding_sha256=binding_sha, final=result, selection=read(ROOT / "protocol.json")["selection"]))
    atomic_json(directory / "run_status.json", dict(state="trained_final_locked", step=600, final=result, updated_utc=utc_now()))
    del final, model, optimizer, control_history
    torch.cuda.empty_cache()
    return result


def load_final_model(final, device):
    verify_entry(final)
    model = engine.new_model(source_arm(), base_protocol(), device)
    saved = torch.load(final["path"], map_location="cpu", weights_only=False)
    model.load_state_dict(saved["model"], strict=True)
    assert model_state_hash(model) == saved["model_state_sha256"] == final["model_state_sha256"]
    model.eval()
    del saved
    return model


def evaluate_real(final, binding_sha, device):
    fold, seed = final["fold"], final["seed"]
    directory = ROOT / f"results/runs/fold_{fold}/seed_{seed}"
    target = directory / "evaluation"
    receipt = target / "complete.json"
    if receipt.exists():
        value = read(receipt)
        assert value["final_sha256"] == final["sha256"] and value["binding_sha256"] == binding_sha
        for item in value["files"]:
            verify_entry(item)
        return read(target / "records.json")["records"]
    if target.exists() and any(target.iterdir()):
        raise RuntimeError("Partial real evaluation retained; audit before recovery, no silent mixed overwrite")
    target.mkdir(parents=True, exist_ok=True)
    model = load_final_model(final, device)
    before = model_state_hash(model)
    rows, files = [], []
    for r in [r for r in records() if r["fold"] == fold]:
        with torch.inference_mode():
            out = model(engine.record_image(r).unsqueeze(0).to(device))
            pred224 = engine.decode_detections(out, score_threshold=.3, nms_iou=.3, topk=10)[0]
            candidate224 = engine.decode_detections(out, score_threshold=0., nms_iou=1., topk=10)[0]
            arrays = {key: out[key][0].float().cpu().numpy() for key in ("center_logits", "curve_logits", "tangent")}
            arrays["center_probability"] = out["center_logits"][0, 0].sigmoid().cpu().numpy()
        pred = engine.original_predictions(pred224, r["width"], r["height"])
        candidates = engine.original_predictions(candidate224, r["width"], r["height"])
        match = engine.match_one_to_one(pred, r["boxes"], .5)
        heat = target / (r["id"] + ".npz")
        with heat.open("xb") as stream:
            np.savez_compressed(stream, **arrays, original_width=r["width"], original_height=r["height"], input_size=224)
        row = dict(id=r["id"], fold=fold, seed=seed, arm="geometry_replay", image_path=r["path"], image_sha256=r["sha256"],
                   group_id=r["group_id"], width=r["width"], height=r["height"], ground_truth_boxes_native=r["boxes"], predictions_native=pred,
                   predictions_input224=pred224, top10_candidates_before_threshold_and_nms_native=candidates, center_heatmap=str(heat),
                   gt_region_scores=engine.gt_region_scores(arrays["center_probability"], r["boxes"], r["width"], r["height"]),
                   final_sha256=final["sha256"], source_sha256=SOURCE_SHA, binding_sha256=binding_sha, scope=SCOPE, **match)
        rows.append(row); files.append(entry(heat))
    assert before == model_state_hash(model)
    atomic_json(target / "records.json", dict(records=rows, metrics=engine.pooled_metrics(rows), read_only_state_verified=True))
    files.append(entry(target / "records.json"))
    atomic_json(receipt, dict(completed_utc=utc_now(), final_sha256=final["sha256"], binding_sha256=binding_sha, files=files))
    del model
    torch.cuda.empty_cache()
    return rows


def retention_dataset():
    old = Path(base_protocol()["source_assets"]).parent
    manifest = read(old / "results/synthetic_evaluation/validation/manifest.json")
    assert manifest["split"] == "validation" and manifest["target_family"] == "arch_spiral" and len(manifest["records"]) == 256
    sampler = family_sampler()
    arrays = {k: [] for k in ("image", "curve", "tangent", "tangent_valid")}
    for i, record in enumerate(manifest["records"]):
        sample = sampler(i, "validation", 2026, "arch_spiral")
        expected = np.round(np.moveaxis(sample["image"], 0, -1)*255).astype(np.uint8)
        with Image.open(record["path"]) as im:
            actual = np.asarray(im.convert("RGB"))
        assert np.array_equal(expected, actual) and sample["boxes"].tolist() == record["boxes"]
        arrays["image"].append(np.moveaxis(actual.astype(np.float32)/255, -1, 0))
        for k in ("curve", "tangent", "tangent_valid"):
            arrays[k].append(sample[k])
    return {k: torch.from_numpy(np.stack(v)) for k, v in arrays.items()}, manifest


def evaluate_retention(final, data, validation, binding_sha, device):
    target = ROOT / f"results/retention/fold_{final['fold']}_seed_{final['seed']}.json"
    receipt = target.with_suffix(".complete.json")
    if receipt.exists():
        r = read(receipt)
        assert r["final_sha256"] == final["sha256"] and r["binding_sha256"] == binding_sha
        verify_entry(r["file"])
        return read(target)["metrics"]
    if target.exists():
        raise RuntimeError("Uncommitted retention result exists; retained for explicit audit")
    model = load_final_model(final, device)
    before = model_state_hash(model)
    sums = dict(curve_tp=0, curve_fp=0, curve_fn=0, soft_intersection=0., soft_prediction_sum=0., soft_target_sum=0., foreground_bce_sum=0., foreground_pixels=0,
                background_bce_sum=0., background_pixels=0, axial_error_degree_sum=0., valid_direction_pixels=0., tp=0, fp=0, fn=0, gt_count=0)
    predictions = []
    with torch.inference_mode():
        for start in range(0, 256, 4):
            b = {k: v[start:start+4].to(device) for k, v in data.items()}
            out = model(b["image"]); p = out["curve_logits"].sigmoid(); truth = b["curve"]; fg = truth.ge(.5); predicted = p.ge(.5)
            bce = F.binary_cross_entropy_with_logits(out["curve_logits"], truth, reduction="none")
            sums["curve_tp"] += int((predicted & fg).sum()); sums["curve_fp"] += int((predicted & ~fg).sum()); sums["curve_fn"] += int((~predicted & fg).sum())
            sums["soft_intersection"] += float((p*truth).double().sum()); sums["soft_prediction_sum"] += float(p.double().sum()); sums["soft_target_sum"] += float(truth.double().sum())
            sums["foreground_bce_sum"] += float((bce*fg).double().sum()); sums["foreground_pixels"] += int(fg.sum())
            sums["background_bce_sum"] += float((bce*~fg).double().sum()); sums["background_pixels"] += int((~fg).sum())
            cosine = (out["tangent"]*b["tangent"]).sum(1, keepdim=True).clamp(-1, 1)
            degrees = .5*torch.acos(cosine)*180/np.pi
            sums["axial_error_degree_sum"] += float((degrees*b["tangent_valid"]).double().sum()); sums["valid_direction_pixels"] += float(b["tangent_valid"].double().sum())
            detected = engine.decode_detections(out, score_threshold=.3, nms_iou=.3, topk=10)
            for offset, pred in enumerate(detected):
                r = validation["records"][start+offset]
                match = engine.match_one_to_one(pred, r["boxes"], .5)
                for k in ("tp", "fp", "fn", "gt_count"):
                    sums[k] += match[k]
                predictions.append(dict(id=r["id"], predictions=pred, **{k: match[k] for k in ("tp", "fp", "fn", "gt_count")}))
    assert before == model_state_hash(model)
    metrics = dict(fold=final["fold"], seed=final["seed"], arm="geometry_replay", image_count=256, final_sha256=final["sha256"],
                   curve_pixel_f1=2*sums["curve_tp"]/max(1, 2*sums["curve_tp"]+sums["curve_fp"]+sums["curve_fn"]),
                   curve_soft_dice=2*sums["soft_intersection"]/max(1e-12, sums["soft_prediction_sum"]+sums["soft_target_sum"]),
                   curve_balanced_bce=sums["foreground_bce_sum"]/max(1, sums["foreground_pixels"])+sums["background_bce_sum"]/max(1, sums["background_pixels"]),
                   axial_mean_error_degrees=sums["axial_error_degree_sum"]/max(1, sums["valid_direction_pixels"]),
                   detection_f1=2*sums["tp"]/max(1, 2*sums["tp"]+sums["fp"]+sums["fn"]), raw_sums=sums, model_unchanged=True)
    atomic_json(target, dict(metrics=metrics, predictions=predictions, bce_reporting_convention="sum of foreground/background means, same as prior retention diagnostic; training uses mean across present classes"))
    atomic_json(receipt, dict(final_sha256=final["sha256"], binding_sha256=binding_sha, file=entry(target)))
    del model
    torch.cuda.empty_cache()
    return metrics


def control_rows():
    output = []
    for fold in range(3):
        for seed in SEEDS:
            directory = old_dir(fold, seed) / "evaluation/test/geometry_pretrained"
            receipt = read(directory / "complete.json")
            for f in receipt["files"]:
                if f["path"].endswith(".json") and not f["path"].endswith("summary.json"):
                    r = read(f["path"])
                    r.update(fold=fold, seed=seed, arm="ordinary_control_reused")
                    output.append(r)
    assert len(output) == 117
    return output


def write_csv(path, fields, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: r[k] for k in fields} for r in rows)


def aggregate(replay_rows, retention, finals, binding_sha):
    rows = control_rows() + replay_rows
    assert len(rows) == 234
    metrics, fold_metrics = [], []
    for arm in ("ordinary_control_reused", "geometry_replay"):
        for seed in SEEDS:
            subset = [r for r in rows if r["arm"] == arm and r["seed"] == seed]
            assert len(subset) == 39 and len({r["id"] for r in subset}) == 39 and sum(r["gt_count"] for r in subset) == 45
            metrics.append(dict(arm=arm, seed=seed, images=39, **engine.pooled_metrics(subset)))
            for fold in range(3):
                items = [r for r in subset if r["fold"] == fold]
                fold_metrics.append(dict(arm=arm, seed=seed, fold=fold, images=len(items), **engine.pooled_metrics(items)))
    diffs = [dict(seed=s, replay_minus_control_f1=next(r["f1"] for r in metrics if r["arm"] == "geometry_replay" and r["seed"] == s)-next(r["f1"] for r in metrics if r["arm"] == "ordinary_control_reused" and r["seed"] == s)) for s in SEEDS]
    stats = {arm: {k: dict(mean=float(np.mean([r[k] for r in metrics if r["arm"] == arm])), sample_sd=float(np.std([r[k] for r in metrics if r["arm"] == arm], ddof=1))) for k in ("precision", "recall", "f1")} for arm in ("ordinary_control_reused", "geometry_replay")}
    fields = ["arm", "seed", "images", "tp", "fp", "fn", "gt_count", "precision", "recall", "f1"]
    write_csv(ROOT / "results/seed_metrics.csv", fields, metrics)
    write_csv(ROOT / "results/fold_metrics.csv", ["fold"]+fields, fold_metrics)
    atomic_json(ROOT / "results/oof_records.json", dict(records=rows, real_images_per_seed_arm=39, boxes_per_seed_arm=45, scope=SCOPE))
    csv_rows = [dict(id=r["id"], seed=r["seed"], fold=r["fold"], arm=r["arm"], tp=r["tp"], fp=r["fp"], fn=r["fn"], final_sha256=r["final_sha256"],
                     image_sha256=r["image_sha256"], truth=json.dumps(r["ground_truth_boxes_native"]), predictions=json.dumps(r["predictions_native"]),
                     center_heatmap=r["center_heatmap"], source_sha256=r["source_sha256"]) for r in rows]
    write_csv(ROOT / "results/oof_source.csv", list(csv_rows[0]), csv_rows)
    prior = [r for r in read(RETENTION / "results/summary.json")["results"] if r["arm"] == "geometry_pretrained"]
    summary = dict(state="computations_complete_pending_numeric_visual_audit", completed_utc=utc_now(), binding_sha256=binding_sha,
                   new_formal_updates=5400, new_runs=9, controls_reused=9, actual_optimizer_steps_per_new_run=600,
                   extra_compute_disclosure="Replay adds two synthetic forwards/backwards to four real images at each update; FLOPs are not matched to historical controls", scope=SCOPE,
                   seed_metrics=metrics, fold_metrics=fold_metrics, paired_differences=diffs, mean_and_sample_sd=stats,
                   replay_retention=retention, prior_control_and_source_retention=prior, finals=finals,
                   no_threshold_or_checkpoint_selection=True, independent_new_pretraining_seeds=False, real_negative_evaluation=False)
    atomic_json(ROOT / "results/summary.json", summary)
    return summary


def run(device):
    binding_sha = verify_binding()
    assert read(ROOT / "review/preflight.json")["status"] == "PASS"
    cfg = read(ROOT / "protocol.json")
    assert cfg["steps"] == 600 and cfg["seeds"] == list(SEEDS) and cfg["geometry_weight"] == 1.
    cache_index = {(r["seed"], r["step"]): r for r in read(ROOT / "data/cache_manifest.json")["records"]}
    assert len(cache_index) == 1800
    finals = []
    for fold in range(3):
        for seed in SEEDS:
            status("starting_or_resuming_run", fold=fold, seed=seed, completed_runs=len(finals), binding_sha256=binding_sha)
            finals.append(run_training(fold, seed, cache_index, binding_sha, device))
    commit(ROOT / "results/all_finals_lock.json", dict(binding_sha256=binding_sha, finals=finals, thresholds=cfg["selection"], all_locked_before_new_real_inference=True))
    rows = []
    for final in finals:
        rows += evaluate_real(final, binding_sha, device)
        status("evaluating_locked_real", completed_images=len(rows), total_images=117, completed_runs=9, binding_sha256=binding_sha)
    data, validation = retention_dataset()
    retained = []
    for final in finals:
        retained.append(evaluate_retention(final, data, validation, binding_sha, device))
        status("evaluating_geometry_retention", completed_models=len(retained), total_models=9, completed_runs=9, binding_sha256=binding_sha)
    verify_binding(include_cache=False)
    summary = aggregate(rows, retained, finals, binding_sha)
    status(summary["state"], completed_runs=9, completed_formal_updates=5400, metrics=summary["mean_and_sample_sd"], binding_sha256=binding_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("init", "prepare", "bind", "verify", "run"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    owns = False
    try:
        if args.mode == "init":
            init()
        elif args.mode == "prepare":
            prepare()
        elif args.mode == "bind":
            print(json.dumps(dict(binding_sha256=bind())))
        elif args.mode == "verify":
            print(json.dumps(dict(status="PASS", binding_sha256=verify_binding())))
        else:
            assert torch.cuda.is_available()
            with ProcessLock(ROOT) as lock:
                owns = True
                atomic_json(ROOT / "process.json", lock.identity)
                run(torch.device("cuda"))
    except BaseException as exc:
        error = dict(utc=utc_now(), mode=args.mode, message=str(exc), error_type=type(exc).__name__, traceback=traceback.format_exc(), owns_process_lock=owns)
        path = ROOT / ("results/errors/" + args.mode + "_" + uuid.uuid4().hex + ".json")
        atomic_json(path, error)
        if owns:
            status("failed", error=entry(path))
        print(json.dumps(error, ensure_ascii=False), file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
