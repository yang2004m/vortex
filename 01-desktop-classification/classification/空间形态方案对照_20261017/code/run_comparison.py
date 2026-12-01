"""Signed bounded screen -> locked replication -> fixed same-weight diagnostics.

Original datasets/models and the preceding experiments are read-only. The
39 previously observed localization images are internal development/confirmation,
not a fresh blind test. No finite budget guarantees an improved model.
"""
from __future__ import annotations
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
os.environ.setdefault('PYTHONHASHSEED', '2026')
os.environ.setdefault('MPLBACKEND', 'Agg')
import argparse
import contextlib
import gc
import hashlib
import math
from pathlib import Path
import platform
import random
import shutil
import sys
import time
import traceback
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn import functional as F
from common import (ROOT, PROJECT, OLD_CODE, configuration, now, sha, read_json,
                    write_json, write_csv, freeze, replace_closed, assert_inside,
                    current_sources, data_manifest, verify_binding, legacy_training)

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
legacy = legacy_training()
sys.path.append(str(OLD_CODE))
from backbone_variants import state_sha256


def configure_runtime(config, seed=None):
    seed = int(config['seed'] if seed is None else seed)
    torch.set_num_threads(config['torch_threads'])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config['deterministic']
    torch.use_deterministic_algorithms(config['deterministic'])


def atomic_save(path, payload):
    path = assert_inside(ROOT, path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(ROOT).free < 3*2**30:
        raise OSError('Less than3GiB free on the experiment volume; checkpoint not started')
    temporary = path.with_name(path.name+f'.{os.getpid()}.{time.time_ns()}.tmp')
    with temporary.open('wb') as stream:
        torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
    replace_closed(temporary, path)


def load_torch(path):
    with Path(path).open('rb') as stream:
        return torch.load(stream, map_location='cpu', weights_only=False)


def asset_signatures():
    directory = ROOT/'assets'
    return {str(path.resolve()): sha(path) for path in sorted(directory.rglob('*'))
            if path.is_file() and path.suffix.lower() not in {'.pyc','.tmp','.lock'}
            and '__pycache__' not in path.parts and '.git' not in path.parts
            and '.cache' not in path.parts}


def preflight(freeze_sources=False):
    config = configuration(); configure_runtime(config)
    from morphology_model import ARMS, build_model
    from evaluate_morphology import prepare_inputs
    assert list(ARMS) == config['arms'], 'Model/runner arms disagree'
    rows, digest = data_manifest()
    assert sha(config['source_checkpoint']) == config['source_checkpoint_sha256']
    write_csv(ROOT/'results/input_manifest.csv', rows)
    prepared = prepare_inputs(ROOT)
    assert len(prepared['localization']) == 39 and len(prepared['negatives']) == 40
    # Download/public license feasibility must be resolved before all-arm freeze.
    manifest = ROOT/'assets/teacher_asset_manifest.json'
    if not manifest.exists():
        raise FileNotFoundError('Teacher assets are not prepared: '+str(manifest))
    import PIL, scipy, torchvision, timm
    environment = dict(at=now(), executable=sys.executable, python=sys.version,
        platform=platform.platform(), torch=torch.__version__, torchvision=torchvision.__version__,
        numpy=np.__version__, scipy=scipy.__version__, pillow=PIL.__version__, timm=timm.__version__,
        cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        input_samples=len(rows), data_sha256=digest, source_checkpoint_sha256=sha(config['source_checkpoint']),
        source_sha256=current_sources(), asset_sha256=asset_signatures(), original_inputs_read_only=True,
        temporal_modeling=False)
    write_json(ROOT/'checks/environment_and_inputs.json', environment)
    if freeze_sources:
        acceptance = read_json(ROOT/'review/p1_acceptance.json')
        expected = dict(source_sha256=current_sources(), asset_sha256=asset_signatures(),
                        data_sha256=digest, source_checkpoint_sha256=config['source_checkpoint_sha256'])
        assert acceptance['status'] == 'PASS'
        for key,value in expected.items():
            if acceptance.get(key) != value:
                raise RuntimeError('Independent P1 evidence is stale: '+key)
        binding = dict(**expected, p1_sha256=sha(ROOT/'review/p1_acceptance.json'))
        freeze(ROOT/'results/binding.json', binding)
        snapshots = ROOT/'snapshots'; snapshots.mkdir(exist_ok=True)
        snapshot_rows = []
        for path, digest_value in expected['source_sha256'].items():
            source = Path(path)
            if source.suffix == '.py' or source == ROOT/'config.json':
                target = snapshots/(digest_value[:12]+'_'+source.name)
                if target.exists():
                    assert sha(target) == digest_value
                else:
                    shutil.copy2(source, target)
                snapshot_rows.append(dict(original=path, copy=str(target), sha256=digest_value))
        write_json(snapshots/'source_copies.json', snapshot_rows)
    print(f'preflight PASS samples={len(rows)} frozen={freeze_sources}', flush=True)
    return rows


@contextlib.contextmanager
def run_lock():
    import msvcrt
    path = ROOT/'results/run.lock'; path.parent.mkdir(exist_ok=True)
    stream = path.open('a+b')
    try:
        if path.stat().st_size == 0:
            stream.write(b'0'); stream.flush()
        stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    except BaseException:
        stream.close(); raise RuntimeError('Another process holds the experiment lock')
    try:
        yield
    finally:
        stream.seek(0); msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1); stream.close()


def branch_strength(epoch, config):
    fraction = min(1., max(0., (epoch-1)/max(config['branch_warmup_epochs']-1, 1)))
    return config['maximum_branch_strength']*fraction


def auxiliary_loss(arm, bundle, inputs, config, teacher=None, ridge_truth=None, topology_weight=1.):
    # No human localization labels enter this function.
    zero = bundle['logits'].float().sum()*0.
    if arm not in {'ridge_bce','cldice','dino'}:
        return dict(total=zero)
    from structure_supervision import ridge_target, soft_cldice
    with torch.autocast(device_type=inputs.device.type, enabled=False):
        if arm == 'dino':
            if teacher is None:
                raise RuntimeError('Frozen public DINO teacher required')
            with torch.no_grad():
                truth = teacher(inputs.detach())['dense'].float().detach()
            student = bundle['student_dense20'].float()
            if student.shape != truth.shape or not torch.isfinite(truth).all():
                raise RuntimeError('DINO dense target mismatch/nonfinite')
            cosine = (1.-F.cosine_similarity(student, truth, dim=1, eps=1e-6)).mean()
            return dict(total=config['dino_auxiliary_weight']*cosine, dino_cosine=cosine)
        target = (ridge_target(inputs.detach(), size=80) if ridge_truth is None else ridge_truth).float().detach().clamp(0,1)
        prediction = bundle['arc_logits80'].float()
        if prediction.shape != target.shape:
            raise RuntimeError('Ridge head/target mismatch')
        bce = F.binary_cross_entropy_with_logits(prediction, target)
        topo = (soft_cldice(prediction.sigmoid(), target,
                           iterations=config['skeleton_iterations'])*topology_weight if arm == 'cldice' else zero)
        total = config['auxiliary_loss_weight']*(bce+config['cldice_extra_weight']*topo)
        return dict(total=total, ridge_bce=bce, soft_cldice=topo)


def training_step(model, arm, inputs, targets, optimizer, scaler, weights, config, device, teacher=None):
    inputs, targets = inputs.to(device), targets.to(device)
    denominator = weights[targets].sum()
    ridge_truth = valid_topology = None
    if arm in {'ridge_bce','cldice'}:
        from structure_supervision import ridge_target, soft_skeleton
        # The same effective-batch target construction is used in both matched
        # auxiliary arms. No model graphs or human localization labels enter it.
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            ridge_truth = ridge_target(inputs.detach(), size=80).float().detach().clamp(0,1)
            if arm == 'cldice':
                valid_topology = soft_skeleton(ridge_truth, config['skeleton_iterations']).sum((1,2,3))>0
    topology_count = int(valid_topology.sum()) if valid_topology is not None else 0
    rng = legacy._rng_state(); retries = 0
    while True:
        if retries:
            legacy._restore_rng(rng)
        optimizer.zero_grad(set_to_none=True)
        logits_parts, ce_total, aux_total = [], 0., 0.
        terms = {}
        for start in range(0, len(targets), config['microbatch_size']):
            xx, yy = inputs[start:start+config['microbatch_size']], targets[start:start+config['microbatch_size']]
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=config['amp'] and device.type == 'cuda'):
                bundle = model.forward_bundle(xx, return_maps=False)
                logits = bundle['logits']
                ce = F.cross_entropy(logits, yy, weight=weights, reduction='sum')/denominator
                fraction = len(yy)/len(targets)
                topology_weight = 1.
                if arm == 'cldice':
                    valid_micro = int(valid_topology[start:start+len(yy)].sum())
                    # soft_cldice averages only nonempty target skeletons.
                    # Undo the outer sample weighting for this term so empty
                    # samples cannot dilute it differently across microbatches.
                    topology_weight = valid_micro/topology_count/fraction if topology_count else 0.
                truth = None if ridge_truth is None else ridge_truth[start:start+len(yy)]
                losses = auxiliary_loss(arm, bundle, xx, config, teacher, truth, topology_weight)
                total = ce+losses['total']*fraction
            if not bool(torch.isfinite(total).item()):
                raise FloatingPointError('Nonfinite forward loss')
            scaler.scale(total).backward()
            ce_total += float(ce.detach()); aux_total += float(losses['total'].detach())*fraction
            for key,value in losses.items():
                terms[key] = terms.get(key, 0.)+float(value.detach())*fraction
            logits_parts.append(logits.detach())
        scaler.unscale_(optimizer)
        flags = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
        finite = bool(torch.stack(flags).all().item()) if flags else False
        if finite:
            norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip_norm']))
            if not math.isfinite(norm):
                raise FloatingPointError('Nonfinite clipped gradient norm')
            if not all(bool(torch.isfinite(p.grad).all()) for p in model.parameters() if p.grad is not None):
                raise FloatingPointError('Gradient clipping produced nonfinite values')
            scaler.step(optimizer); scaler.update()
            return dict(logits=torch.cat(logits_parts), ce=ce_total, auxiliary=aux_total,
                ce_numerator=ce_total*float(denominator), ce_denominator=float(denominator),
                auxiliary_terms=terms, retries=retries, gradient_norm=norm)
        if not scaler.is_enabled() or retries >= 8:
            raise FloatingPointError('Nonfinite gradient after bounded AMP retries')
        scaler.step(optimizer); scaler.update(); retries += 1


def optimizer_for(model, config):
    existing, added = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (added if name.startswith('morph_') else existing).append(parameter)
    groups = [dict(params=existing, lr=config['lr'], group_name='original')]
    if added:
        groups.append(dict(params=added, lr=config['lr']*config['new_parameter_lr_multiplier'], group_name='new'))
    optimizer = torch.optim.AdamW(groups, weight_decay=config['weight_decay'])
    def multiplier(epoch):
        return config['minimum_lr_ratio']+(1-config['minimum_lr_ratio'])*(1+math.cos(math.pi*epoch/config['epochs']))/2
    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def train_arm(arm, rows, binding, seed=2026, stage='screen', selection_sha=None):
    from morphology_model import build_model, load_checkpoint
    config = dict(configuration(), seed=int(seed), run_stage=stage, arm=arm)
    configure_runtime(config)
    directory = ROOT/'results/training'/stage/arm/f'seed_{seed}'
    directory.mkdir(parents=True, exist_ok=True)
    status_path, latest_path = directory/'run_status.json', directory/'latest.pt'
    identity = dict(arm=arm, seed=seed, stage=stage, config=config, binding=binding, selection_sha256=selection_sha)
    device = torch.device(config['device'])
    train_rows, val_rows = ([r for r in rows if r['split']==split] for split in ['train','val'])
    train_ds = legacy.PairedDataset(train_rows, True, seed)
    val_loader = DataLoader(legacy.PairedDataset(val_rows), batch_size=config['microbatch_size'], shuffle=False, num_workers=0)
    counts = np.bincount([r['class_id'] for r in train_rows], minlength=2)
    weights = torch.tensor(len(train_rows)/(2*counts), dtype=torch.float32, device=device)
    model = build_model(checkpoint=config['source_checkpoint'], arm=arm, seed=seed, device=device,
                        model_config=config['model_config'])
    model.set_branch_strength(0.)
    teacher = None
    if arm == 'dino':
        from structure_supervision import FrozenDinoTeacher
        teacher = FrozenDinoTeacher(asset_root=ROOT/'assets', device=device, image_size=config['teacher_image_size'])
    optimizer, scheduler = optimizer_for(model, config)
    scaler = torch.amp.GradScaler('cuda', enabled=config['amp'] and device.type=='cuda')
    initial_state = state_sha256(model.state_dict())
    shared_initial = model.shared_initial_state_sha256
    history, start_epoch, best_correct, best_epoch, amp_retries = [], 1, -1, 0, 0

    def payload(epoch, metrics):
        return dict(model=model.state_dict(), **model.checkpoint_metadata(), stage=stage,
            epoch=epoch, config=config, identity=identity, metrics=metrics,
            metadata=dict(initial_state_sha256=initial_state, shared_initial_state_sha256=shared_initial,
                source_checkpoint_sha256=config['source_checkpoint_sha256'], data_sha256=binding['data_sha256'],
                source_sha256=binding['source_sha256']))

    if latest_path.exists():
        journal = load_torch(latest_path)
        if journal['identity'] != identity:
            raise RuntimeError('Resume identity mismatch')
        model.load_state_dict(journal['model'], strict=True)
        model.set_branch_strength(journal['branch_strength'])
        optimizer.load_state_dict(journal['optimizer']); scheduler.load_state_dict(journal['scheduler'])
        scaler.load_state_dict(journal['scaler'])
        initial_state = journal['metadata']['initial_state_sha256']
        shared_initial = journal['metadata']['shared_initial_state_sha256']
        history, start_epoch = journal['history'], journal['epoch']+1
        best_correct, best_epoch, amp_retries = journal['best_correct'], journal['best_epoch'], journal['total_amp_retries']
        best_snapshot = journal['best_snapshot']
        if [r['epoch'] for r in history] != list(range(1,journal['epoch']+1)):
            raise RuntimeError('Incomplete resumed epoch journal')
        if any(r['train_samples']!=4380 or r['val_samples']!=1095 for r in history):
            raise RuntimeError('Incomplete resumed sample coverage')
        best_path = directory/'best.pt'
        needs_repair = not best_path.exists()
        if best_path.exists():
            existing = load_torch(best_path)
            needs_repair = existing['epoch']!=best_snapshot['epoch'] or state_sha256(existing['model'])!=state_sha256(best_snapshot['model'])
            del existing
        if needs_repair:
            if best_path.exists():
                replace_closed(best_path, directory/f'best_interrupted_{time.time_ns()}.pt')
            atomic_save(best_path, best_snapshot)
        write_csv(directory/'epoch_metrics.csv', history)
        if journal['epoch']==config['epochs']:
            final = {key:journal[key] for key in ['model','format_version','arm','model_config','branch_strength',
                     'source_checkpoint_sha256','source_checkpoint_epoch','shared_initial_state_sha256',
                     'seed','stage','epoch','config','identity','metrics','metadata']}
            final_path = directory/'final.pt'
            if final_path.exists():
                previous = load_torch(final_path)
                assert previous['identity']==identity and state_sha256(previous['model'])==state_sha256(journal['model'])
                del previous
            else:
                atomic_save(final_path, final)
        legacy._restore_rng(journal['rng'])
        if status_path.exists() and read_json(status_path).get('status')=='completed':
            status = read_json(status_path)
            assert sha(directory/'final.pt')==status['final_checkpoint_sha256']
            assert sha(directory/'best.pt')==status['best_checkpoint_sha256']
            del model, optimizer, scheduler, scaler, teacher, journal
            gc.collect(); torch.cuda.empty_cache()
            return status
        del journal
    else:
        # Construction of all original/added/teacher modules must not alter the
        # common training random stream, and augmentation has its own CPU RNG.
        configure_runtime(config)
        zero_metrics, zero_predictions = legacy.evaluate_model(model, val_loader, device, weights, True)
        if zero_metrics['correct'] != 885:
            raise RuntimeError('Epoch0 initialization oracle mismatch: '+str(zero_metrics['correct']))
        write_json(directory/'epoch_zero_metrics.json', zero_metrics)
        write_csv(directory/'epoch_zero_predictions.csv', zero_predictions)
        best_correct = zero_metrics['correct']; best_snapshot = payload(0, zero_metrics)
        best_snapshot['model'] = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        atomic_save(directory/'best.pt', best_snapshot)
        write_json(directory/'initialization.json', dict(initial_state_sha256=initial_state,
            shared_initial_state_sha256=shared_initial, source_checkpoint_sha256=config['source_checkpoint_sha256'],
            source_checkpoint_epoch=96, seed=seed, class_counts=counts.tolist(), class_weights=weights.cpu().tolist(),
            epoch_zero_classification=zero_metrics, parameters=sum(p.numel() for p in model.parameters()),
            teacher_used=(arm=='dino')))

    for epoch in range(start_epoch, config['epochs']+1):
        verify_binding(False)
        if (ROOT/'STOP_AFTER_EPOCH').exists():
            write_json(status_path, dict(status='paused', arm=arm, seed=seed, stage=stage, completed_epoch=epoch-1, at=now()))
            raise InterruptedError('User stop marker present; completed epoch journal retained')
        began = time.perf_counter()
        used_lrs = [float(g['lr']) for g in optimizer.param_groups]
        model.set_branch_strength(0. if arm=='baseline' else branch_strength(epoch, config))
        model.train(); train_ds.epoch=epoch
        order = legacy.epoch_order(len(train_ds), seed, epoch)
        loader = DataLoader(train_ds, batch_size=config['batch_size'], sampler=order, num_workers=0, drop_last=False)
        truth, predicted, seen = [], [], []
        numerator, denominator, sample_count, retry_count = 0.,0.,0,0
        auxiliary, gradient_norm, auxiliary_terms = 0.,0.,{}
        for step_index,(inputs,targets,paths,_hashes) in enumerate(loader,1):
            value = training_step(model,arm,inputs,targets,optimizer,scaler,weights,config,device,teacher)
            count = len(targets); sample_count+=count; retry_count+=value['retries']
            numerator+=value['ce_numerator']; denominator+=value['ce_denominator']
            auxiliary+=value['auxiliary']*count; gradient_norm+=value['gradient_norm']*count
            for key,term in value['auxiliary_terms'].items():
                auxiliary_terms[key]=auxiliary_terms.get(key,0.)+term*count
            truth.extend(targets.tolist()); predicted.extend(value['logits'].argmax(1).cpu().tolist()); seen.extend(paths)
            if step_index==1 or step_index%50==0:
                write_json(status_path, dict(status='running',arm=arm,seed=seed,stage=stage,completed_epoch=epoch-1,
                    current_epoch=epoch,total_epochs=config['epochs'],step=step_index,total_steps=len(loader),
                    samples_this_epoch=sample_count,branch_strength=model.branch_strength,updated_at=now()))
        if sample_count!=4380 or seen!=[train_ds.rows[index]['relative_path'] for index in order]:
            raise RuntimeError('Paired full-epoch order/sample contract violated')
        metrics,_ = legacy.evaluate_model(model,val_loader,device,weights,False)
        scheduler.step(); amp_retries+=retry_count
        train_metrics=legacy.metrics_from_predictions(truth,predicted)
        improved=metrics['correct']>best_correct
        if improved:
            best_correct,best_epoch=metrics['correct'],epoch
        record=dict(stage=stage,arm=arm,seed=seed,epoch=epoch,train_samples=sample_count,val_samples=1095,
            train_accuracy=train_metrics['accuracy'],train_ce=numerator/denominator,auxiliary_loss=auxiliary/sample_count,
            mean_gradient_norm=gradient_norm/sample_count,val_accuracy=metrics['accuracy'],val_correct=metrics['correct'],
            val_f1=metrics['f1'],val_loss=metrics['loss'],used_lr=used_lrs[0],used_lrs=used_lrs,
            next_lr=float(optimizer.param_groups[0]['lr']),branch_strength=model.branch_strength,
            duration_seconds=time.perf_counter()-began,amp_retries=retry_count,best_epoch=best_epoch,
            sample_order_sha256=hashlib.sha256('\n'.join(seen).encode()).hexdigest(),
            augmentation_schedule_sha256=hashlib.sha256('\n'.join(str(legacy._derived_seed(seed,epoch,r['relative_path'])) for r in train_ds.rows).encode()).hexdigest())
        record.update({f'aux_{k}':v/sample_count for k,v in auxiliary_terms.items()})
        history.append(record); checkpoint=payload(epoch,metrics)
        if improved:
            best_snapshot=dict(checkpoint,model={k:v.detach().cpu().clone() for k,v in model.state_dict().items()})
        journal=dict(checkpoint,optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
            rng=legacy._rng_state(),history=history,best_correct=best_correct,best_epoch=best_epoch,
            total_amp_retries=amp_retries,best_snapshot=best_snapshot)
        atomic_save(latest_path,journal)
        if improved:
            atomic_save(directory/'best.pt',best_snapshot)
        if epoch==config['epochs']:
            atomic_save(directory/'final.pt',checkpoint)
        write_csv(directory/'epoch_metrics.csv',history)
        write_json(status_path,dict(status='running',stage=stage,arm=arm,seed=seed,completed_epoch=epoch,
            total_epochs=config['epochs'],best_epoch=best_epoch,best_accuracy=best_correct/1095,last_epoch=record,updated_at=now()))
        print(f'{stage}/{arm}/seed{seed} epoch={epoch}/{config["epochs"]} val_acc={metrics["accuracy"]:.4f} aux={record["auxiliary_loss"]:.5f} seconds={record["duration_seconds"]:.1f}',flush=True)

    checkpoint = journal = best_snapshot = None
    del model,optimizer,scheduler,scaler,teacher
    gc.collect(); torch.cuda.empty_cache()
    formal={}
    for kind in ['best','final']:
        loaded,saved=load_checkpoint(directory/(kind+'.pt'),device=device)
        metric,predictions=legacy.evaluate_model(loaded,val_loader,device,weights,True)
        if metric['correct']!=saved['metrics']['correct']:
            raise RuntimeError('Strict reload classification mismatch')
        metric.update(checkpoint_epoch=saved['epoch'],checkpoint_sha256=sha(directory/(kind+'.pt')),strict_reload=True,arm=arm,seed=seed,stage=stage)
        formal[kind]=metric
        write_json(directory/(kind+'_metrics.json'),metric)
        write_csv(directory/(kind+'_predictions.csv'),predictions)
        del loaded,saved; gc.collect(); torch.cuda.empty_cache()
    status=dict(status='completed',stage=stage,arm=arm,seed=seed,completed_epoch=config['epochs'],best_epoch=best_epoch,
        total_amp_retries=amp_retries,final_checkpoint_sha256=sha(directory/'final.pt'),best_checkpoint_sha256=sha(directory/'best.pt'),
        final=formal['final'],best=formal['best'],completed_at=now())
    write_json(status_path,status)
    return status


def extract_rank(result):
    loc=[x for x in result['localization_summaries'] if x['fold']=='development' and x['map']=='M3_PSA_x_SAF' and x['gate']=='ungated']
    neg=[x for x in result['negative_summaries'] if x['map']=='M3_PSA_x_SAF' and x['gate']=='ungated']
    assert len(loc)==len(neg)==1
    loc,neg=loc[0],neg[0]
    fp=float(neg.get('false_positives_per_image',neg.get('fp_per_image',neg.get('predictions_per_image',float('nan')))))
    if not math.isfinite(fp):
        raise RuntimeError('Negative FP/image schema missing')
    params=result.get('parameter_count',result.get('parameters'))
    if isinstance(params,dict):
        params=params.get('total_parameters',params.get('total'))
    return dict(arm=result['arm'],f1=float(loc['f1']),tp=int(loc['tp']),fp=int(loc['fp']),fn=int(loc['fn']),
        negative_fp_per_image=fp,parameters=int(params),classification_accuracy=float(result['classification']['accuracy']),
        checkpoint_sha256=result['checkpoint_sha256'])


def select_candidates(results,config):
    ranks=[extract_rank(x) for x in results if x['arm'] in config['arms']]
    assert {x['arm'] for x in ranks}==set(config['arms'])
    lookup={x['arm']:x for x in ranks}
    ordered=sorted([x for x in ranks if x['arm']!='baseline'],
                   key=lambda x:(-x['f1'],-x['tp'],x['negative_fp_per_image'],x['parameters'],x['arm']))
    qualified=[]
    rules=config['selection']
    for item in ordered:
        references=['baseline'] if item['arm']=='highres' else ['baseline','highres']
        checks=[]
        for ref_name in references:
            ref=lookup[ref_name]
            checks.append(dict(reference=ref_name,
                f1_pass=item['f1']>=ref['f1']+rules['minimum_f1_absolute_gain']-1e-12,
                tp_pass=item['tp']>=ref['tp']+rules['minimum_tp_gain'],
                negative_pass=item['negative_fp_per_image']<=ref['negative_fp_per_image']+rules['maximum_negative_fp_per_image_increase']+1e-12))
        item['qualification_checks']=checks
        item['qualified']=all(all(c[k] for k in ['f1_pass','tp_pass','negative_pass']) for c in checks)
        if item['qualified']:
            qualified.append(item['arm'])
    candidates=qualified[:config['maximum_selected_candidates']]
    fallback=not candidates
    if fallback:
        candidates=[ordered[0]['arm']]
    arms=list(dict.fromkeys(['baseline','highres',*candidates]))
    plan=[dict(arm='source',seed=config['seed'],stage='confirmation',training_required=False)]
    plan += [dict(arm=arm,seed=seed,stage='confirmation',training_required=(seed!=config['seed']))
          for seed in [config['seed'],*config['confirmation_seeds']] for arm in arms]
    total_epochs=len(config['arms'])*config['epochs']+sum(x['training_required'] for x in plan)*config['epochs']
    assert total_epochs<=config['maximum_arm_epochs']
    return dict(status='locked',locked=True,at=now(),selection_scope='development',ranked_adaptations=ordered,
        candidate_arms=candidates,diagnostic_arm=candidates[0],fallback_unqualified_candidate=fallback,
        engineering_thresholds_not_significance=True,confirmation_plan=plan,planned_training_arm_epochs=total_epochs,
        screen_checkpoint_sha256={x['arm']:x['checkpoint_sha256'] for x in results},
        confirmation_history=config['localization_folds']['historical_exposure'],
        no_third_search_round=True,strength_diagnostics_not_optimization=config['mechanism_strengths'])


def pipeline():
    config=configuration(); configure_runtime(config)
    with run_lock():
        binding,rows=verify_binding(True,True)
        process=dict(status='running',pid=os.getpid(),started_at=now(),executable=sys.executable,
            command=[str(Path(__file__).resolve()),'--run'],root=str(ROOT))
        write_json(ROOT/'process.json',process)
        try:
            from evaluate_morphology import evaluate_checkpoint
            from report_morphology import report
            statuses=[]; screen=[]
            screen.append(evaluate_checkpoint(ROOT,config['source_checkpoint'],'source','source','source',config['seed'],device=config['device']))
            for arm in config['arms']:
                write_json(ROOT/'results/pipeline_status.json',dict(status='screen_training',arm=arm,seed=config['seed'],completed_runs=len(statuses),screen_total=8,at=now()))
                statuses.append(train_arm(arm,rows,binding,config['seed'],'screen'))
                path=ROOT/'results/training/screen'/arm/f'seed_{config["seed"]}'/'final.pt'
                screen.append(evaluate_checkpoint(ROOT,path,arm,'screen',arm,config['seed'],device=config['device']))
                write_json(ROOT/'results/screen_summary.json',screen)
                write_json(ROOT/'results/training_summary.json',statuses)
            # This immutable decision precedes all new confirmation inference.
            selection_path=ROOT/'results/selection.json'
            if selection_path.exists():
                selection=read_json(selection_path)
                candidate=select_candidates(screen,config)
                candidate['at']=selection['at']
                if candidate!=selection:
                    raise RuntimeError('Selection differs from its locked decision')
            else:
                selection=select_candidates(screen,config); freeze(selection_path,selection)
            selection_sha=sha(selection_path)
            confirmation=[]
            confirmation.append(evaluate_checkpoint(ROOT,config['source_checkpoint'],'source','confirmation','source',config['seed'],device=config['device']))
            for item in selection['confirmation_plan']:
                arm,seed=item['arm'],item['seed']
                if arm=='source':
                    continue  # The same explicitly planned source was evaluated above.
                write_json(ROOT/'results/pipeline_status.json',dict(status='confirmation',arm=arm,seed=seed,
                    completed_runs=len(statuses),planned_arm_epochs=selection['planned_training_arm_epochs'],selection_sha256=selection_sha,at=now()))
                if item['training_required']:
                    statuses.append(train_arm(arm,rows,binding,seed,'confirmation',selection_sha))
                    path=ROOT/'results/training/confirmation'/arm/f'seed_{seed}'/'final.pt'
                else:
                    path=ROOT/'results/training/screen'/arm/f'seed_{seed}'/'final.pt'
                confirmation.append(evaluate_checkpoint(ROOT,path,arm,'confirmation',arm,seed,device=config['device']))
                write_json(ROOT/'results/confirmation_summary.json',confirmation)
                write_json(ROOT/'results/training_summary.json',statuses)
            # No candidate/strength is selected from the confirmation scores.
            arm=selection['diagnostic_arm']; seed=config['seed']
            path=ROOT/'results/training/screen'/arm/f'seed_{seed}'/'final.pt'
            diagnostics=[]
            for strength in config['mechanism_strengths']:
                label=strength.__str__().replace('.','p')
                result=evaluate_checkpoint(ROOT,path,arm,'mechanism_alpha_'+label,arm,seed,device=config['device'],strength_override=strength)
                result['mechanism_strength']=strength; diagnostics.append(result)
                write_json(ROOT/'results/mechanism_summary.json',diagnostics)
            verify_binding(True,True)
            write_json(ROOT/'results/pipeline_status.json',dict(status='rendering',at=now()))
            report(ROOT)
            verify_binding(False,True)
            completed=sum(s['completed_epoch'] for s in statuses)
            assert completed==selection['planned_training_arm_epochs']
            final=dict(status='computations_complete_pending_independent_p2',completed_at=now(),
                completed_training_runs=len(statuses),completed_arm_epochs=completed,
                selection_sha256=selection_sha,requires_actual_visual_qa=True,no_further_search=True)
            write_json(ROOT/'results/pipeline_status.json',final)
            process.update(final); write_json(ROOT/'process.json',process)
        except BaseException as error:
            failure=dict(status='paused' if isinstance(error,InterruptedError) else 'failed',at=now(),pid=os.getpid(),
                exception_type=type(error).__name__,error=str(error),traceback=traceback.format_exc())
            # Retain every failure instead of overwriting the first evidence.
            name='failure_'+str(time.time_ns())+'.json'
            write_json(ROOT/'review'/name,failure)
            write_json(ROOT/'results/pipeline_status.json',failure)
            process.update(failure); write_json(ROOT/'process.json',process)
            raise


def smoke(device_name='cuda:0', only_arms=None):
    """One real paired minibatch, gradients and strict roundtrip for every arm."""
    from morphology_model import build_model,load_checkpoint
    config=configuration(); configure_runtime(config)
    rows,_=data_manifest()
    train=[r for r in rows if r['split']=='train']
    per_class=config['batch_size']//2
    selected=[r for c in [0,1] for r in [x for x in train if x['class_id']==c][:per_class]]
    assert len(selected)==config['batch_size']
    dataset=legacy.PairedDataset(selected,True,config['seed']); dataset.epoch=1
    xx,yy,paths,_=next(iter(DataLoader(dataset,batch_size=config['batch_size'],shuffle=False)))
    device=torch.device(device_name)
    arms=config['arms'] if only_arms is None else list(only_arms)
    assert arms and len(arms)==len(set(arms)) and set(arms)<=set(config['arms'])
    suffix='' if only_arms is None else '_subset'
    evidence=[]; shared=None
    for arm in arms:
        configure_runtime(config)
        model=build_model(config['source_checkpoint'],arm=arm,seed=config['seed'],device=device,model_config=config['model_config'])
        current=model.shared_initial_state_sha256
        if shared is None: shared=current
        assert current==shared, 'Shared initialization differs'
        model.eval()
        with torch.inference_mode():
            before=model.forward_bundle(xx[:1].to(device),return_maps=True)
        oracle=before['logits'].cpu().clone()
        teacher=None
        if arm=='dino':
            from structure_supervision import FrozenDinoTeacher
            teacher=FrozenDinoTeacher(ROOT/'assets',device=device,image_size=config['teacher_image_size'])
        model.set_branch_strength(0. if arm=='baseline' else .5); model.train()
        optimizer,_=optimizer_for(model,config)
        scaler=torch.amp.GradScaler('cuda',enabled=config['amp'] and device.type=='cuda')
        weights=torch.tensor([1.,1.3],device=device)
        if device.type=='cuda': torch.cuda.reset_peak_memory_stats(device)
        started=time.perf_counter()
        result=training_step(model,arm,xx,yy,optimizer,scaler,weights,config,device,teacher)
        if not math.isfinite(result['ce']) or not math.isfinite(result['auxiliary']):
            raise RuntimeError('Smoke produced nonfinite metrics')
        path=ROOT/'checks'/('smoke_'+arm+suffix+'.pt')
        atomic_save(path,dict(model=model.state_dict(),**model.checkpoint_metadata()))
        model.eval()
        with torch.inference_mode():
            first=model.forward_bundle(xx[:1].to(device),return_maps=True)
        del before,teacher,optimizer,scaler,model; gc.collect(); torch.cuda.empty_cache()
        restored,_=load_checkpoint(path,device=device); restored.eval()
        with torch.inference_mode():
            second=restored.forward_bundle(xx[:1].to(device),return_maps=True)
        assert torch.equal(first['logits'],second['logits']), 'Strict smoke logits differ'
        for key in first['maps']:
            assert torch.equal(first['maps'][key],second['maps'][key]), 'Strict smoke map differs'
        evidence.append(dict(arm=arm,shared_initial_state_sha256=shared,
            ce=result['ce'],auxiliary=result['auxiliary'],gradient_norm=result['gradient_norm'],amp_retries=result['retries'],
            elapsed_seconds=time.perf_counter()-started,checkpoint_sha256=sha(path),strict_reload=True,
            effective_batch_size=len(yy),microbatch_size=config['microbatch_size'],
            peak_cuda_bytes=int(torch.cuda.max_memory_allocated(device)) if device.type=='cuda' else None,
            output_native_sizes={k:list(v.shape) for k,v in first['maps_native'].items()}))
        del first,second,restored; gc.collect(); torch.cuda.empty_cache()
        print('SMOKE PASS '+arm,flush=True)
    write_json(ROOT/('checks/integration_smoke'+suffix+'.json'),dict(status='PASS',at=now(),device=str(device),
        examples=paths,arms=evidence,shared_initial_state_sha256=shared,source_sha256=current_sources()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight',action='store_true'); modes.add_argument('--freeze',action='store_true')
    modes.add_argument('--smoke',action='store_true'); modes.add_argument('--run',action='store_true')
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    if args.preflight or args.freeze: preflight(args.freeze)
    elif args.smoke: smoke(args.device)
    else: pipeline()


if __name__=='__main__':
    main()
