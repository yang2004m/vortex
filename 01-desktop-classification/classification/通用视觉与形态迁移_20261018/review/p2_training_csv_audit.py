"""Read-only exact training JSON-to-CSV audit, independent of report builder."""
import csv
import hashlib
import io
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

root = Path.cwd()
def read(path):
    return json.loads((root/path).read_text(encoding='utf-8'))
def sha(path):
    return hashlib.sha256((root/path).read_bytes()).hexdigest()
def cell(value):
    if value is None:
        return ''
    if isinstance(value, (list, dict)):
        return json.dumps(value,ensure_ascii=False,sort_keys=True)
    return str(value)

summary_path = Path('results/training_summary.json')
runs = read(summary_path)['runs']
errors = []
inputs = {str(summary_path):sha(summary_path)}
expected_runs, expected_history = [], []
run_columns = ['arm','seed','stage','status','progress_unit','completed_steps','planned_steps','completed_epochs','planned_epochs','primary_checkpoint','best_epoch','best_sha256','final_sha256','final_sha','strict_reload']
prefix = ['arm','seed','stage','progress_unit','primary_checkpoint','step','epoch']
for run in runs:
    folder = Path(f'results/training/screen/{run["arm"]}/seed_{run["seed"]}')
    status_path, history_path = folder/'run_status.json', folder/'history.json'
    status, history = read(status_path), read(history_path)
    inputs.update({str(status_path):sha(status_path),str(history_path):sha(history_path)})
    if run != status or history != run['history']:
        errors.append(run['arm']+': training_summary differs from raw status/history')
    if run['status'] != 'complete' or not (run['completed_steps'] == run['planned_steps'] == 1500):
        errors.append(run['arm']+': incomplete training summary')
    values = {key:run.get(key) for key in run_columns}
    values['progress_unit'] = 'optimizer_steps'
    values['final_sha256'] = run.get('final_sha256') or run.get('final_sha')
    expected_runs.append(values)
    if [row['step'] for row in history] != list(range(1,1501)):
        errors.append(run['arm']+': incomplete/duplicated raw history')
    for item in history:
        expected_history.append(dict(arm=run['arm'],seed=run['seed'],stage=run['stage'],progress_unit='optimizer_steps',primary_checkpoint=run['primary_checkpoint'],**item))
history_columns = prefix+sorted({key for row in expected_history for key in row}-set(prefix))
tables = {}
for filename, expected, columns in [('training_runs.csv',expected_runs,run_columns),('training_history.csv',expected_history,history_columns)]:
    path = Path('reports/source')/filename
    inputs[str(path)] = sha(path)
    reader = csv.DictReader(io.StringIO((root/path).read_text(encoding='utf-8-sig'),newline=''))
    actual = list(reader)
    wanted = [{key:cell(row.get(key)) for key in columns} for row in expected]
    mismatch = [index+2 for index,(a,b) in enumerate(zip(actual,wanted)) if a != b]
    if reader.fieldnames != columns or len(actual) != len(wanted) or mismatch:
        errors.append(filename+': CSV schema/rows mismatch')
    tables[filename] = dict(actual_rows=len(actual),expected_rows=len(wanted),header_exact=reader.fieldnames==columns,all_cells_exact=actual==wanted,mismatch_csv_line_numbers=mismatch[:20],sha256=inputs[str(path)])
for path, initial_sha in inputs.items():
    if sha(path) != initial_sha:
        errors.append(path+': changed during audit')
out = dict(gate='P2_training_source_csv_subaudit',status='FAIL' if errors else 'PASS',created_utc=datetime.now(timezone.utc).isoformat(),
    scope='Exact ordered raw run_status/history -> training_summary -> two training source CSV checks, no report mutation or training.',
    command=[sys.executable,'-B','review/p2_training_csv_audit.py'],script_sha256=sha('review/p2_training_csv_audit.py'),
    runs=len(runs),optimizer_history_rows=len(expected_history),tables=tables,input_sha256=inputs,p0_p1_findings=errors)
(root/'review/p2_training_csv_audit.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:out[k] for k in ('status','runs','optimizer_history_rows','tables','p0_p1_findings')},ensure_ascii=True))
sys.exit(1 if errors else 0)
