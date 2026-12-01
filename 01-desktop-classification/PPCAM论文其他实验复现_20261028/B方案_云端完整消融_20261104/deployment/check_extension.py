import datetime as dt
import json
from pathlib import Path
import sys
import tempfile
from extend_to_96 import eligible, append_only, validate_job

here = Path(__file__).resolve().parent
policy = json.loads((here / 'extension_policy.json').read_text(encoding='utf-8'))
cutoff = dt.datetime.fromisoformat(policy['completion_cutoff']).timestamp()
assert eligible(dict(status='PASS', completed=44, total=44, utc='2026-11-05T07:29:59+08:00'), cutoff)
for changed in [dict(status='INCOMPLETE'), dict(completed=43), dict(total=96),
                dict(utc='2026-11-05T07:30:00+08:00'), dict(utc='2026-11-05T07:30:01+08:00')]:
    r = dict(status='PASS', completed=44, total=44, utc='2026-11-05T07:29:59+08:00')
    r.update(changed)
    assert not eligible(r, cutoff), changed
sys.path.insert(0, str(here.parent / 'aurora_b_cloud'))
from experiments import plan
old, full = plan('overnight'), plan('full')
extra = append_only(old, full)
assert len(extra) == 52 and {j['seed'] for j in extra} == {27, 28}
assert not ({j['job'] for j in extra} & {j['job'] for j in old})
changed = [*full]; changed[0] = dict(full[0], seed=99)
try:
    append_only(old, changed)
except AssertionError:
    pass
else:
    raise AssertionError('Altered existing plan accepted')
# A plausible completion flag with incorrect training counts must be rejected.
with tempfile.TemporaryDirectory(dir=here) as tmp:
    root = Path(tmp); job = old[0]; out = root / job['job']
    (root / 'process_exits').mkdir(); (out / 'final').mkdir(parents=True); (out / 'source').mkdir()
    def put(path, data): path.write_text(json.dumps(data), encoding='utf-8')
    put(root / 'process_exits' / (job['job'] + '.json'), dict(exit_code=0, timeout=False))
    put(out / 'job.json', job)
    counts = dict(optimizer_updates=7020, attempts_started=7020, attempts_completed=7020)
    completion = dict(status='PASS', formal_training_complete=True, source_epochs=20, adapt_epochs=100, counts=counts)
    put(out / 'completion_receipt.json', completion)
    train = dict(status='PASS', old_task_checkpoints_loaded=False, counts=counts)
    put(out / 'training_receipt.json', train)
    put(out / 'final' / 'predictions.json', []); put(out / 'source' / 'predictions.json', [])
    assert validate_job(root, job)['updates'] == 7020
    train['counts'] = dict(optimizer_updates=7019, attempts_started=7020, attempts_completed=7019)
    put(out / 'training_receipt.json', train)
    try:
        validate_job(root, job)
    except AssertionError:
        pass
    else:
        raise AssertionError('Incomplete job accepted')
result = dict(status='PASS', exact_cutoff_boundary_checked=True, original_44_preserved=True,
              added_unique_jobs=52, failed_or_partial_jobs_rejected=True, new_gpu_forwards=0, new_optimizer_updates=0)
(here / 'extension_check.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
print(json.dumps(result))
