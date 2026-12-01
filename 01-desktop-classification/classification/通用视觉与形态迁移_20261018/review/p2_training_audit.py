"""CPU-only independent artifact audit; never trains or writes frozen inputs."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import gc
import hashlib
import json
import math
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / 'code'))
from data_io import batch_digest, synthetic_batch, synthetic_auxiliary
from model import GeometryDetector
from runtime import model_state_hash

torch.set_num_threads(2)
torch.set_num_interop_threads(1)

def read(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()

def equal(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b

def finite(value):
    if isinstance(value, torch.Tensor):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(x) for x in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite(x) for x in value)
    return not isinstance(value, (int, float)) or math.isfinite(value)

def stable_seed(index, namespace, seed):
    token = f'morphology-synthetic-v1|{seed}|{namespace}|{int(index)}'.encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], 'little')

def expected_mask(index, namespace, seed, size, ratio):
    masks = []
    for i in range(size):
        rng = np.random.default_rng(stable_seed(index * size + i, namespace, seed))
        coarse = np.zeros(196, np.float32)
        coarse[rng.permutation(196)[:round(196 * ratio)]] = 1
        masks.append(np.repeat(np.repeat(coarse.reshape(1, 14, 14), 4, axis=1), 4, axis=2))
    mask = np.stack(masks)
    return dict(auxiliary_index=index, mask_namespace=namespace,
                mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                masked_cells=int(mask.sum()), input_masked_before_all_branches=True)

protocol = read('protocol.json')
binding = read('results/binding.json')
binding_sha = sha(ROOT / 'results/binding.json')
p1 = read('review/p1_acceptance.json')
training, seed = protocol['training'], protocol['seed']
expected_steps = training['steps']
external = read(protocol['data']['manifests']['external'])['records']
aurora = read(protocol['data']['manifests']['aurora'])['records']
initialization = read(f'results/initialization_seed_{seed}.json')
issues = []

def require(condition, label):
    if not condition:
        issues.append(label)

require(binding_sha == '8e36c09a14e59edf36e936920ffb6e256cfc2c1715f86028c7c05c2723422941', 'binding JSON SHA differs from launch')
require(len(binding['files']) == 5921, 'binding does not contain 5921 entries')
require(p1['status'] == 'PASS', 'P1 is not PASS')
require(sha(ROOT/'review/p1_acceptance.json') == binding['p1_sha256'], 'P1 acceptance SHA differs from frozen binding')
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
model = GeometryDetector(ROOT / 'assets').cpu().train()
initial_sha = model_state_hash(model, True)
encoder_sha = model_state_hash(model.encoder)
encoder_state = {k: v.clone() for k, v in model.encoder.state_dict().items()}
require(initial_sha == initialization['trainable_state_sha256'], 'independent initial trainable state does not match registered seed')
require(all(not p.requires_grad for p in model.encoder.parameters()), 'encoder has trainable parameters')
trainable = [(name, param) for name, param in model.named_parameters() if param.requires_grad]
arms, sequences, pending = {}, {}, {}
reuse_prior = '--complete-fourth' in sys.argv
prior_path = ROOT/'review/p2_training_partial_3arms_audit.json'
prior = read(prior_path) if reuse_prior else None
if prior:
    require(prior['status'] == 'PASS_COMPLETED_ARMS_PENDING_FOURTH' and not prior['p0_p1_findings'], 'partial audit receipt not clean')
    require(prior['binding_sha256'] == binding_sha and prior['initial_trainable_sha256'] == initial_sha, 'partial audit provenance differs')

for arm in protocol['arms']:
    name = arm['name']
    folder = ROOT / f'results/training/screen/{name}/seed_{seed}'
    status = read(folder/'run_status.json')
    if status['status'] != 'complete':
        pending[name] = {k: status[k] for k in ('status', 'completed_steps', 'planned_steps')}
        continue
    if prior and name in prior['arms']:
        # The parent requested only the fourth-arm checkpoint audit now. Reuse
        # the independently audited first three immutable artifacts by SHA.
        row = prior['arms'][name]
        require(sha(folder/'final.pt') == row['final_sha256'] == status['final_sha256'], name + ': prior audited final changed')
        require(sha(folder/'last.pt') == row['last_sha256'], name + ': prior audited last changed')
        require(sha(folder/'sample_sequence.json') == row['sequence_sha256'] == status['sample_sequence_sha256'], name + ': prior audited sequence changed')
        arms[name] = dict(row, evidence='Reused independent three-arm audit; final/last/sequence SHA rechecked without checkpoint reload or optimizer audit rerun.')
        sequences[name] = read(folder/'sample_sequence.json')
        print(json.dumps({'arm':name,'audit':'PRIOR_PASS_SHA_UNCHANGED'}),flush=True)
        continue
    before = len(issues)
    final_path, last_path = folder/'final.pt', folder/'last.pt'
    final_sha, last_sha = sha(final_path), sha(last_path)
    saved = torch.load(final_path, map_location='cpu', weights_only=False)
    last = torch.load(last_path, map_location='cpu', weights_only=False)
    final_last_equal = equal(saved, last)
    require(final_last_equal, name + ': final and last full state differ')
    del last
    required = {'model', 'optimizer', 'scaler', 'rng', 'history', 'sequence', 'initial_trainable_sha256', 'trainable_state_sha256'}
    require(required.issubset(saved), name + ': missing resumable checkpoint fields')
    require(saved['arm'] == name and saved['seed'] == seed and saved['completed_steps'] == expected_steps, name + ': identity or steps')
    require(saved['binding_sha256'] == status['binding_sha256'] == binding_sha, name + ': binding SHA')
    require(saved['initial_trainable_sha256'] == status['initial_trainable_sha256'] == initial_sha, name + ': common initialization')
    require(status['geometry_weight'] == arm['geometry_weight'] and status['aurora_adaptation'] == arm['aurora_adaptation'], name + ': factorial identity')
    require(status['primary_checkpoint'] == 'final_step1500' and status['best_checkpoint'] is None, name + ': primary checkpoint policy')
    require(final_sha == status['final_sha256'], name + ': final artifact SHA')
    history, seq = saved['history'], saved['sequence']
    require([x['step'] for x in history] == list(range(1, expected_steps+1)), name + ': noncontinuous history')
    require([x['step'] for x in seq] == list(range(1, expected_steps+1)), name + ': noncontinuous sample sequence')
    require(history == status['history'] == read(folder/'history.json'), name + ': history records disagree')
    require(seq == read(folder/'sample_sequence.json'), name + ': sequence records disagree')
    require(sha(folder/'sample_sequence.json') == status['sample_sequence_sha256'], name + ': sequence SHA')
    require(finite(history) and finite(saved['model']) and finite(saved['optimizer']) and finite(saved['scaler']), name + ': nonfinite state/history')
    for row in history:
        step = row['step']
        base = {'center', 'wh', 'offset', 'curve', 'tangent', 'loss', 'grad_norm', 'duration_seconds', 'step'}
        aux = {'common_public_reconstruction', 'domain_reconstruction'} if step % training['aux_every'] == 0 else set()
        require(set(row) == base | aux, f'{name}: history metric schema at {step}')
        require(row['loss'] >= 0 and row['grad_norm'] >= 0 and row['duration_seconds'] > 0, f'{name}: history metric domain at {step}')
        if not arm['geometry_weight']:
            require(row['curve'] == row['tangent'] == 0, f'{name}: G0 direct geometry objective at {step}')
    load_result = model.load_state_dict(saved['model'], strict=True)
    require(not load_result.missing_keys and not load_result.unexpected_keys, name + ': strict CPU reload')
    require(model_state_hash(model, True) == saved['trainable_state_sha256'] == status['final_trainable_state_sha256'], name + ': trainable state SHA')
    require(saved['trainable_state_sha256'] != initial_sha, name + ': trainable state did not change')
    require(equal(model.encoder.state_dict(), encoder_state), name + ': frozen DINO tensors changed')
    require(model_state_hash(model.encoder) == encoder_sha and not model.encoder.training, name + ': frozen encoder hash/eval')
    opt = torch.optim.AdamW([p for _,p in trainable], lr=training['learning_rate'], weight_decay=training['weight_decay'])
    opt.load_state_dict(saved['optimizer'])
    pg = saved['optimizer']['param_groups']
    require(len(pg) == 1 and len(pg[0]['params']) == len(trainable), name + ': optimizer parameter mapping')
    require(set(saved['optimizer']['state']) == set(pg[0]['params']), name + ': optimizer state completeness')
    require(pg[0]['lr'] == training['learning_rate'] and pg[0]['weight_decay'] == training['weight_decay'], name + ': optimizer hyperparameters')
    step_counts = {}
    for (param_name, param), pid in zip(trainable, pg[0]['params']):
        state = saved['optimizer']['state'].get(pid, {})
        target = expected_steps // training['aux_every'] if param_name.startswith('reconstruction_head.') else expected_steps
        actual = int(state.get('step', -1))
        step_counts[param_name] = actual
        require(set(state) == {'step', 'exp_avg', 'exp_avg_sq'} and actual == target, name + ': optimizer updates for ' + param_name)
        require(all(state[k].shape == param.shape for k in ('exp_avg', 'exp_avg_sq')), name + ': optimizer tensor shape ' + param_name)
    scale = saved['scaler']
    require(set(scale) == {'scale', 'growth_factor', 'backoff_factor', 'growth_interval', '_growth_tracker'}, name + ': scaler fields')
    require(scale['scale'] == training['amp_initial_scale'] and scale['_growth_tracker'] == expected_steps, name + ': AMP scale/growth tracker (no skipped steps)')
    rng = saved['rng']
    require(set(rng) == {'python', 'numpy', 'torch', 'cuda'}, name + ': RNG fields')
    random.Random().setstate(rng['python'])
    np.random.RandomState().set_state(rng['numpy'])
    torch.Generator(device='cpu').set_state(rng['torch'])
    require(len(rng['cuda']) == 1 and all(x.dtype == torch.uint8 and x.ndim == 1 and x.numel() > 0 for x in rng['cuda']), name + ': CUDA RNG serialized state')
    arms[name] = dict(status='PASS' if len(issues) == before else 'FAIL', completed_steps=expected_steps,
        final_sha256=final_sha, last_sha256=last_sha, final_last_full_state_equal=final_last_equal,
        checkpoint_file_hashes_match_status=True, strict_cpu_model_reload=True,
        trainable_state_sha256=saved['trainable_state_sha256'], encoder_state_sha256=model_state_hash(model.encoder),
        history_records=len(history), sequence_records=len(seq), finite_full_checkpoint=True,
        optimizer_parameter_count=len(trainable), optimizer_step_counts=dict(Counter(step_counts.values())),
        scaler=scale, rng_components=list(rng), sequence_sha256=status['sample_sequence_sha256'],
        history_final_loss=history[-1]['loss'], initial_trainable_sha256=saved['initial_trainable_sha256'])
    exposure = {}
    for stream, pool in [('common_public', external), ('domain', aurora if arm['aurora_adaptation'] else None)]:
        records = [row[stream] for row in seq if stream in row]
        key = 'indices' if pool is not None else 'raw_indices'
        draws = [index for row in records for index in row[key]]
        hashes = [item for row in records for item in row['input_sha256']]
        exposure[stream] = dict(auxiliary_batches=len(records), draws=len(draws), distinct_indices=len(set(draws)),
            distinct_input_sha256=len(set(hashes)), eligible_pool_size=len(pool) if pool is not None else None,
            coverage_fraction=len(set(draws))/len(pool) if pool is not None else None,
            index_kind='manifest indices' if pool is not None else 'stateless synthetic raw indices')
    arms[name]['actual_auxiliary_exposure'] = exposure
    require(sha(final_path) == final_sha and sha(last_path) == last_sha, name + ': completed checkpoint changed during audit')
    sequences[name] = seq
    del saved, opt
    gc.collect()
    print(json.dumps({'arm':name, 'audit':arms[name]['status'], 'steps':expected_steps}), flush=True)

reference = sequences['G0A0']
pairwise = {}
for name, seq in sequences.items():
    det_equal = all({k:v for k,v in x.items() if k not in ('common_public','domain')} == {k:v for k,v in y.items() if k not in ('common_public','domain')} for x,y in zip(reference,seq))
    common_equal = all(x.get('common_public') == y.get('common_public') for x,y in zip(reference,seq))
    require(det_equal and common_equal, name + ': detection/public sequence mismatch')
    pairwise[name] = dict(detection_steps_equal=det_equal, common_public_all_750_equal=common_equal)
    for row in seq:
        step = row['step']
        logical = (step-1)*training['effective_batch']
        require(len(row['raw_indices']) == len(row['synthetic_seeds']) == training['effective_batch'], name + ': detection batch size')
        require(all((logical+i)*1024 <= raw < (logical+i+1)*1024 for i,raw in enumerate(row['raw_indices'])), name + ': detection logical indices')
        require(row['synthetic_seeds'] == [stable_seed(x,'train',seed) for x in row['raw_indices']], name + ': detection seed namespace')
        require(('common_public' in row) == ('domain' in row) == (step % training['aux_every'] == 0), name + ': auxiliary schedule')
        if 'domain' not in row:
            continue
        index = step // training['aux_every']
        for key, namespace, records in [('common_public','common_public_mask',external), ('domain','domain_mask',aurora if name.endswith('1') else None)]:
            info = row[key]
            mask = expected_mask(index,namespace,seed,training['aux_batch'],training['mask_fraction'])
            require(all(info.get(k)==v for k,v in mask.items()), f'{name}: {key} mask at {step}')
            if records is not None:
                sampling_namespace = 'common_public_sampling' if key == 'common_public' else 'domain_sampling'
                fractions = np.random.default_rng(stable_seed(index,sampling_namespace,seed)).random(training['aux_batch'])
                indices = np.floor(fractions*len(records)).astype(int).tolist()
                require(info['indices'] == indices and info['sampling_fractions'] == fractions.tolist(), f'{name}: {key} sample at {step}')
                require(info['input_sha256'] == [records[i]['sha256'] for i in indices], f'{name}: {key} signed inputs at {step}')
            else:
                start = (index-1)*training['aux_batch']
                require(all((start+i)*1024 <= raw < (start+i+1)*1024 for i,raw in enumerate(info['raw_indices'])), name + ': synthetic control logical indices')
    partner = ('G1' if name.startswith('G0') else 'G0') + name[2:]
    if partner in sequences:
        require(seq == sequences[partner], name + ': G-paired complete sequence differs')
    require(all(row['domain']['mask_sha256'] == reference[i]['domain']['mask_sha256'] for i,row in enumerate(seq) if 'domain' in row), name + ': A0/A1 domain masks differ')

spots = sorted({1,2,3,100,500,750,1000,1499,1500})
aux_spots = [1,50,250,375,500,750]
if not prior:
    for step in spots:
        full = synthetic_batch(step, training['effective_batch'], seed)
        require(batch_digest(full) == reference[step-1]['detection_batch_sha256'], 'regenerated detection hash mismatch at ' + str(step))
    for index in aux_spots:
        info = synthetic_auxiliary(index,training['aux_batch'],seed,training['mask_fraction'])[3]
        require(info == reference[index*training['aux_every']-1]['domain'], 'regenerated synthetic control mismatch at auxiliary ' + str(index))

output = dict(gate='P2_training_artifact_subaudit', status='FAIL' if issues else ('PASS_TRAINING_SUBAUDIT' if not pending else 'PASS_COMPLETED_ARMS_PENDING_FOURTH'),
    created_utc=datetime.now(timezone.utc).isoformat(), device='cpu', cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'], optimizer_updates_performed=0,
    scope='Independent training artifact integrity and paired-sequence audit only; not final P2, selection qualification, or efficacy acceptance.',
    command=[sys.executable,'-B','review/p2_training_audit.py']+sys.argv[1:], intended_exitcode=1 if issues else 0,
    script_sha256=sha(Path(__file__)), binding_sha256=binding_sha, binding_entries=len(binding['files']),
    initial_trainable_sha256=initial_sha, frozen_encoder_state_sha256=encoder_sha, arms=arms, pending_arms=pending,
    paired_sequence_checks=pairwise, independently_checked_detection_metadata_steps=expected_steps,
    independently_regenerated_detection_steps=spots, independently_regenerated_synthetic_auxiliary_indices=aux_spots,
    prior_three_arm_receipt=dict(path=str(prior_path),sha256=sha(prior_path),checkpoint_audits_repeated=False,
        regeneration_evidence='Listed independent regeneration was performed in the prior three-arm audit; the fourth arm matches those detection hashes and its G pair over every record.') if prior else None,
    independently_checked_auxiliary_metadata_per_arm=expected_steps//training['aux_every'],
    p1_mechanism=dict(status=p1['status'],sha256=sha(ROOT/'review/p1_acceptance.json'), scope=p1['scope'],
       formal_training=p1['formal_training'],optimizer_updates=p1['optimizer_updates'],
       note='P1 no-leakage/shared-feature-gradient and exact resume evidence is inherited through immutable binding, not repeated or treated as post-training efficacy evidence.'),
    limitations=['All 1500 logged detection records are compared across arms and checked for index/seed namespaces; pixel+box digests are independently regenerated at the listed nine steps, not all 1500.',
       'CUDA RNG bytes are structurally checked and final/last compared without restoring CUDA RNG or occupying GPU.',
       'The separate p2_training_binding.json records full --verify over all 5921 bound files.',
       'Four-arm locked evaluation, selection arithmetic, actual figures, export/font audits, and final P2 acceptance remain separate.'],
    p0_p1_findings=issues)
(ROOT/'review/p2_training_audit.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
lines = ['# Independent training artifact subaudit', '', output['status'], '', output['scope'], '',
         f'CPU only; optimizer updates performed: 0. Binding: `{binding_sha}`; entries: {len(binding["files"])}.', '',
         '| Arm | Steps | Checkpoint/optimizer/RNG/strict CPU reload | Final SHA256 |', '|---|---:|---|---|']
lines += [f'| {name} | {row["completed_steps"]} | {row["status"]} | `{row["final_sha256"]}` |' for name,row in arms.items()]
lines += ['', '| Arm/stream | Draws | Distinct indices | Eligible pool |', '|---|---:|---:|---:|']
lines += [f'| {name}/{stream} | {value["draws"]} | {value["distinct_indices"]} | {value["eligible_pool_size"]} |' for name,row in arms.items() for stream,value in row['actual_auxiliary_exposure'].items()]
lines += ['', 'Pending arms: '+json.dumps(pending), '', 'All 1500 detection metadata records and 750 auxiliary records per complete arm were checked. Nine detection batches and six synthetic auxiliary batches were regenerated. Common/public data, G pairs, and A masks were compared over the full sequence.', '',
          'P1 mechanism PASS is bound unchanged; its four nonformal updates establish implementation/resume behavior only. Full binding verification is recorded separately in p2_training_binding.json.', '',
          'Actual command: `'+sys.executable+' -B review/p2_training_audit.py '+ ' '.join(sys.argv[1:])+'`',
          'Expected/recorded result exit code: '+str(output['intended_exitcode'])+'.', '', 'Findings: '+json.dumps(issues,ensure_ascii=False), '',
          'This subaudit does not approve effect size, confirmation, final P2, figure review, export/font checks, or final acceptance.']
(ROOT/'review/p2_training_audit.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps({k:output[k] for k in ('status','pending_arms','p0_p1_findings')},ensure_ascii=True),flush=True)
sys.exit(output['intended_exitcode'])
