"""Resume only when real human labels and an independently signed engine are ready."""
from __future__ import annotations
import argparse
import json
import subprocess
import sys
from pathlib import Path
from bridge_common import ROOT, atomic_json, dataset_readiness, read_json, sha256, utc_now, verify_sources

def acceptance():
    path = ROOT / 'review/engine_acceptance.json'
    if not path.exists():
        return {'passed': False, 'reason': 'Independent engine review is not finished'}
    value = read_json(path)
    if value.get('status') != 'PASS':
        return {'passed': False, 'reason': 'Independent engine review is not PASS'}
    files = value.get('files', [])
    required = {str(p.resolve()) for p in (ROOT / 'code').glob('*.py')}
    required.add(str((ROOT / 'protocol.json').resolve()))
    checked = set()
    for row in files:
        p = Path(row['path']).resolve()
        if not p.is_file() or sha256(p) != row['sha256']:
            return {'passed': False, 'reason': 'Reviewed code changed: ' + str(p)}
        checked.add(str(p))
    if not required.issubset(checked):
        return {'passed': False, 'reason': 'Review does not cover all current code and protocol'}
    return {'passed': True, 'receipt': str(path), 'sha256': sha256(path)}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--run-if-ready', action='store_true')
    args = parser.parse_args()
    verify_sources()
    readiness = dataset_readiness()['readiness']
    reviewed = acceptance()
    lock = ROOT / 'results/final_lock.json'
    state = 'ready_to_run' if readiness['ready'] and reviewed['passed'] else 'waiting_for_human_annotations' if not readiness['ready'] else 'waiting_for_independent_code_review'
    if lock.exists():
        state = 'final_weights_locked_read_existing_run_status'
    result = {'updated_utc': utc_now(), 'state': state, 'data': readiness,
              'independent_engine_review': reviewed, 'formal_training_launched_by_this_check': False,
              'metric_claim': 'No new real F1 until an actual bound experiment is complete'}
    atomic_json(ROOT / 'results/data_readiness.json', readiness)
    atomic_json(ROOT / 'results/project_status.json', result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.run_if_ready and state in ('ready_to_run', 'final_weights_locked_read_existing_run_status'):
        subprocess.run([sys.executable, '-B', str(ROOT / 'code/transfer_engine.py'), '--run'], cwd=ROOT, check=True)

if __name__ == '__main__':
    main()
