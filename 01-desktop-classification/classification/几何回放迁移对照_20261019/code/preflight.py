"""Synthetic-only executable checks; this is local QA, not independent review."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
import replay_experiment as x
import numpy as np
import torch
from snapshots.losses import supervised_loss, loss_normalizers


def same_tree(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same_tree(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same_tree(u, v) for u, v in zip(a, b))
    return a == b


def normalizer_checks():
    aux = x.cache_batch(26, 1)
    # Deliberately make microbatch 0 have no foreground or valid directions.
    aux['curve'][0].zero_(); aux['tangent_valid'][0].zero_()
    logits = torch.linspace(-2, 2, 2*56*56).reshape(2, 1, 56, 56).requires_grad_()
    tangent = torch.zeros(2, 2, 56, 56); tangent[:, 0] = 1.; tangent.requires_grad_()
    out = dict(curve_logits=logits, tangent=tangent)
    den = x.geometry_normalizers(aux)
    full, measured = x.geometry_loss(out, aux, den)
    full.backward()
    expected_grads = (logits.grad.clone(), tangent.grad.clone())
    logits.grad = None; tangent.grad = None
    partial = 0.
    for i in range(2):
        term, _ = x.geometry_loss({k: v[i:i+1] for k,v in out.items()}, {k:v[i:i+1] for k,v in aux.items()}, den)
        partial += float(term.detach()); term.backward()
    assert abs(float(full.detach())-partial) < 2e-6
    assert torch.allclose(logits.grad, expected_grads[0], atol=1e-8, rtol=1e-6)
    assert torch.allclose(tangent.grad, expected_grads[1], atol=1e-8, rtol=1e-6)
    # Independently reproduce the scalar from NumPy logaddexp and target weights.
    z = logits.detach().numpy().astype(np.float64); y = aux['curve'].numpy().astype(np.float64)
    bce = np.logaddexp(0., z)-z*y; fg = y >= .5
    curve = ((bce*fg).sum()/max(1, fg.sum())+(bce*~fg).sum()/max(1,(~fg).sum()))/2
    dot = (tangent.detach().numpy()*aux['tangent'].numpy()).sum(1,keepdims=True).clip(-1,1)
    axial = ((1-dot)*aux['tangent_valid'].numpy()).sum()/max(1,aux['tangent_valid'].sum().item())
    assert abs(curve-measured['aux_curve']) < 2e-6 and abs(axial-measured['aux_axial']) < 2e-6
    # Empty valid-direction masks produce zero axial term, finite curve loss.
    aux['tangent_valid'].zero_()
    no_dir, m = x.geometry_loss(out, aux, x.geometry_normalizers(aux))
    assert torch.isfinite(no_dir) and m['aux_axial'] == 0
    return dict(status='PASS', full_vs_micro_losses=True, full_vs_micro_gradients=True,
                empty_first_microbatch_foreground_and_directions=True, independent_numpy_arithmetic=True, empty_valid_mask_finite=True)


def fixtures():
    sampler = x.family_sampler()
    samples = []
    for index in range(80, 200):
        sample = sampler(index, 'train', 7341, 'log_spiral')
        if len(sample['boxes']):
            try:
                x.detection_targets([sample['boxes']])
                samples.append(sample)
            except ValueError:
                continue
        if len(samples) == 4:
            break
    assert len(samples) == 4
    real = {k:torch.from_numpy(np.stack([s[k] for s in samples])) for k in ('image','curve','tangent','tangent_valid')}
    real['boxes'] = [s['boxes'].tolist() for s in samples]
    aux = x.cache_batch(26, 2)
    return real, aux


def new(device):
    x.seed_all(7341)
    model = x.engine.new_model(x.source_arm(), x.base_protocol(), device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=.0001, weight_decay=.01)
    x.seed_all(7341)
    return model, optimizer


def run():
    torch.set_num_threads(4)
    assert not (x.ROOT/'results/binding.json').exists(), 'Preflight cannot edit frozen acceptance'
    assert torch.cuda.is_available()
    start = time.perf_counter(); device = torch.device('cuda')
    checks = dict(geometry_normalization=normalizer_checks())
    real, aux = fixtures()
    model, optimizer = new(device)
    enc = x.model_state_hash(model.encoder)
    for _ in range(2):
        x.engine.update_once(model, optimizer, real, 2, device)
    expected = x.model_state_hash(model)
    expected_optimizer = copy.deepcopy(optimizer.state_dict())
    del model, optimizer; torch.cuda.empty_cache()
    model, optimizer = new(device)
    for _ in range(2):
        x.update(model, optimizer, real, aux, device, weight=0.)
    assert x.model_state_hash(model) == expected
    assert same_tree(optimizer.state_dict(), expected_optimizer)
    assert x.model_state_hash(model.encoder) == enc
    checks['zero_aux_weight'] = dict(status='PASS', old_control_two_updates_bitwise_equal=True, optimizer_bitwise_equal=True)
    del model, optimizer, expected_optimizer; torch.cuda.empty_cache()
    model, optimizer = new(device)
    before = x.model_state_hash(model)
    m1 = x.update(model, optimizer, real, aux, device)
    assert x.model_state_hash(model) != before and x.model_state_hash(model.encoder) == enc
    curve_grad = sum(float(p.grad.abs().sum()) for p in model.curve_head.parameters() if p.grad is not None)
    direction_grad = sum(float(p.grad.abs().sum()) for p in model.tangent_head.parameters() if p.grad is not None)
    assert curve_grad > 0 and direction_grad > 0 and m1['aux_curve'] > 0 and m1['aux_axial'] > 0
    artifact = x.ROOT/'review/preflight_artifacts/replay_one_step.pt'
    x.atomic_checkpoint(artifact, dict(model=model.state_dict(), optimizer=optimizer.state_dict(), rng=x.rng_state(), model_sha256=x.model_state_hash(model)))
    m2 = x.update(model, optimizer, real, aux, device)
    uninterrupted_hash = x.model_state_hash(model)
    uninterrupted_optimizer = copy.deepcopy(optimizer.state_dict())
    assert x.model_state_hash(model.encoder) == enc and not any(p.grad is not None for p in model.encoder.parameters())
    del model, optimizer; torch.cuda.empty_cache()
    model, optimizer = new(device)
    saved = torch.load(artifact, map_location='cpu', weights_only=False)
    model.load_state_dict(saved['model'], strict=True)
    assert x.model_state_hash(model) == saved['model_sha256']
    optimizer.load_state_dict(saved['optimizer']); x.restore_rng(saved['rng']); del saved
    resumed_metrics = x.update(model, optimizer, real, aux, device)
    assert x.model_state_hash(model) == uninterrupted_hash and resumed_metrics == m2
    assert same_tree(optimizer.state_dict(), uninterrupted_optimizer)
    assert x.model_state_hash(model.encoder) == enc
    checks['replay_resume'] = dict(status='PASS', full_checkpoint_strict_reload=True, next_update_model_optimizer_metrics_bitwise_equal=True,
                                  geometry_head_gradients_nonzero=True, curve_gradient_l1=curve_grad, direction_gradient_l1=direction_grad,
                                  encoder_weights_unchanged=True, encoder_no_grad=True)
    del model, optimizer, uninterrupted_optimizer; torch.cuda.empty_cache()
    # Check all 5400 real batches against audited historical control history and
    # every whole-date exclusion before any formal update, without real inference.
    rs = x.records(); checked = 0
    for fold in range(3):
        train = [r for r in rs if r['fold'] != fold]
        test_groups = {r['group_id'] for r in rs if r['fold'] == fold}
        assert not test_groups & {r['group_id'] for r in train}
        for seed in x.SEEDS:
            cp = x.old_dir(fold,seed)/'checkpoints/geometry_pretrained/final.pt'
            control = torch.load(cp,map_location='cpu',weights_only=False)
            assert control['source_sha256'] == x.SOURCE_SHA and control['completed_optimizer_steps'] == 600 and len(control['history']) == 600
            for step, row in enumerate(control['history'],1):
                expected_ids = [r['id'] for r in x.engine.batch_records(train,seed,step,4)]
                assert expected_ids == row['sample_ids']; checked += 1
            del control
    checks['paired_dates_and_history'] = dict(status='PASS', planned_real_batches_equal_control=checked, date_groups=28, folds=3, real_images_forwarded_in_preflight=0)
    result = dict(status='PASS', completed_utc=x.utc_now(), formal_updates=0, synthetic_only_optimizer_calls=7,
                  optimizer_calls_breakdown=dict(original_control=2, zero_aux_weight=2, replay_uninterrupted=2, replay_resumed_next=1),
                  independent_review=False, review_scope='Local executable QA; inherited original components previously independently audited; no new independent P1 claim',
                  device=torch.cuda.get_device_name(0), elapsed_seconds=time.perf_counter()-start, checks=checks,
                  runner_sha256=x.sha256(x.ROOT/'code/replay_experiment.py'), preflight_source_sha256=x.sha256(__file__),
                  protocol_sha256=x.sha256(x.ROOT/'protocol.json'), fixture_checkpoint=x.entry(artifact))
    x.atomic_json(x.ROOT/'review/preflight.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__ == '__main__':
    run()
