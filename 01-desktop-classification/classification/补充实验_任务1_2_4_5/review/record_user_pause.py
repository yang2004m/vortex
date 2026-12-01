"""Record a user-requested pause after the verified training process has stopped."""
import hashlib
import json
import os
from datetime import datetime, timezone, timedelta
from pathlib import Path

import torch


supplement = Path(__file__).resolve().parents[1]
results = Path('D:/CodexExperiments/classification/20261014_tasks1245')
run = results / 'training/spatial_channel/seed_0042'
latest = run / 'latest.pt'
payload = torch.load(latest, map_location='cpu', weights_only=False)
epoch = int(payload['epoch'])
assert payload['variant'] == 'spatial_channel' and int(payload['seed']) == 42
assert len(payload['history']) == epoch
assert all(key in payload for key in ('optimizer', 'scheduler', 'scaler', 'rng', 'identity', 'provenance'))


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, value):
    temporary = path.with_name(path.name + '.pause.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    os.replace(temporary, path)


expected = {
    'training.py': 'd4a845dc5bb7b8dc690f194f613ca0bdd4368c9b5836bb8cb50891169a6eeda8',
    'training_checks.py': '1987550b7091200bfbbe35d25feecc9be5540a5d1d6a96f14ce185c3a5beaa38',
}
actual = {name: sha256(supplement / 'code' / name) for name in expected}
assert actual == expected, 'Frozen source hashes changed'
now = datetime.now(timezone(timedelta(hours=8))).isoformat()
state = read(results / 'pipeline_status.json')
run_state = read(run / 'run_status.json')
process = read(supplement / 'process.json')
completed = sum(read(p).get('status') == 'completed' for p in (results / 'training').rglob('run_status.json'))
record = {
    'status': 'paused', 'reason': 'explicit_user_request', 'paused_at': now,
    'stopped_pid': 62980, 'process_exit_verified_externally': True,
    'automation_id': 'ppcam-1-2-4-5', 'automation_status': 'PAUSED',
    'completed_training_runs': completed, 'planned_training_runs': 12,
    'variant': payload['variant'], 'seed': payload['seed'],
    'completed_epoch': epoch, 'resume_from_epoch': epoch + 1,
    'latest_checkpoint': str(latest), 'latest_sha256': sha256(latest),
    'best_checkpoint': str(run / 'best.pt'), 'best_sha256': sha256(run / 'best.pt'),
    'checkpoint_cpu_load': 'passed', 'optimizer_scheduler_scaler_rng_present': True,
    'source_sha256': actual,
    'pipeline_status_before_pause': state, 'run_status_before_pause': run_state,
    'note': 'Resume requires a new explicit user request and the same source/config/data signatures. Incomplete epoch work is discarded; saved checkpoints and original inputs remain unchanged.',
}
write(supplement / 'pause_record.json', record)
write(results / 'pause_record.json', record)
state.update(status='paused', pause_reason='explicit_user_request', paused_at=now, updated_at=now)
state['stages'][state['active_stage']].update(status='paused', paused_at=now)
write(results / 'pipeline_status.json', state)
write(supplement / 'pipeline_status.json', state)
run_state.update(status='paused', completed_epoch=epoch, paused_at=now, pause_reason='explicit_user_request')
write(run / 'run_status.json', run_state)
process.update(status='paused', paused_at=now, process_exit_verified=True)
write(supplement / 'process.json', process)
print(json.dumps({key: record[key] for key in ('status', 'completed_training_runs', 'variant', 'seed', 'completed_epoch', 'resume_from_epoch', 'checkpoint_cpu_load', 'automation_status')}, ensure_ascii=True))
