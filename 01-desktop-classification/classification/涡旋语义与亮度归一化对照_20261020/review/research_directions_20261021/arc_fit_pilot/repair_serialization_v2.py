"""Explicit versioned repair; retain frozen v1 and its failed transaction."""
import json
from pathlib import Path
import shutil

from arc_core import dump_json, sha_file

ROOT = Path(__file__).resolve().parent
DEST = ROOT / 'repair_v2'
if DEST.exists():
    raise RuntimeError('Repair version already exists')
receipt = json.loads((ROOT / 'freeze_receipt.json').read_text(encoding='utf-8'))
for name, expected in receipt['files'].items():
    if sha_file(ROOT / name) != expected:
        raise AssertionError('Original frozen version changed')
status = json.loads((ROOT / 'results' / 'status.json').read_text(encoding='utf-8'))
if status['status'] != 'failed_retained' or 'int32 is not JSON serializable' not in status['error']:
    raise AssertionError('Unexpected failed transaction')
DEST.mkdir()
for name in ('arc_core.py', 'prepare_pilot.py', 'run_pilot.py', 'summarize_pilot.py', '任务清单.md'):
    shutil.copy2(ROOT / name, DEST / name)
core = (DEST / 'arc_core.py').read_text(encoding='utf-8')
old = "cell=list(run['cell'])"
assert core.count(old) == 1
core = core.replace(old, "cell=[int(v) for v in run['cell']]")
(DEST / 'arc_core.py').write_text(core, encoding='utf-8')
prep = (DEST / 'prepare_pilot.py').read_text(encoding='utf-8')
prep = prep.replace("version=1, seed=2026", "version=2, seed=2026")
prep = prep.replace("protocol['frozen_files'] = {name:",
                    "protocol['repair'] = dict(original_protocol_sha256='" + receipt['protocol_sha256'] +
                    "', reason='JSON int32 grid index converted to Python int; no numerical fitting change; no classification before repair', conservative_prior_cpu_charge_seconds=60)\n    protocol['resource_limits']['preparations_cpu_seconds'] += 60\n    protocol['frozen_files'] = {name:")
prep = prep.replace("rows = verify_analytical()", "rows = verify_analytical()\n    json.dumps(fit_grid(np.array([[1., 2.], [30., 40.], [64., 60.]]), 32., 0.), allow_nan=False)")
(DEST / 'prepare_pilot.py').write_text(prep, encoding='utf-8')
dump_json(ROOT / 'repair_v2_record.json', dict(
    original_protocol_sha256=receipt['protocol_sha256'], original_status=status['status'],
    reason='numpy.int32 cell index JSON serialization failure',
    old_files_retained=True, classification_runs_before_repair=0,
    numeric_algorithm_or_data_or_classifier_parameters_changed=False,
    conservative_cpu_charge_seconds_for_prior_preparation_failed_attempt_and_repair=60,
    repair_code_sha256=sha_file(Path(__file__)),
    repaired_unfrozen_files={n: sha_file(DEST / n) for n in ('arc_core.py', 'prepare_pilot.py', 'run_pilot.py', 'summarize_pilot.py')}))
print('REPAIR_V2_PREPARED; frozen v1 and failure retained; no classification executed')
