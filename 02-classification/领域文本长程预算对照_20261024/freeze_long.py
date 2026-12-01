from pathlib import Path
import json,hashlib,sys,ast
from datetime import datetime,timezone
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'code'));from common import sha

def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
pre=rd(R/'review/preflight.json');assert pre['state']=='PASS' and pre['protocol_sha256']==sha(R/'protocol.json') and pre['common_sha256']==sha(R/'code/common.py')
assert not (R/'binding.json').exists()
for p in list((R/'code').glob('*.py'))+list(R.glob('*.py'))+list((R/'review').glob('*.py')):ast.parse(p.read_text(encoding='utf-8-sig'))
files={}
def add(p,role):
 p=Path(p).resolve();k=str(p)
 if k not in files:files[k]={'path':p.relative_to(R).as_posix() if p.is_relative_to(R) else str(p),'bytes':p.stat().st_size,'sha256':sha(p),'role':role}
for d in ('code','data','deps','web'):
 for p in sorted((R/d).rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts:add(p,'frozen_training_input')
for p in sorted(R.glob('*.py')):add(p,'setup_source')
for p in ('protocol.json','方案说明.md','review/setup_receipt.json','review/preflight.json'):add(R/p,'protocol_or_preflight')
S=Path(rd(R/'protocol.json')['source_pilot_root'])
add(S/'binding.json','source_pilot_binding')
for e in rd(S/'binding.json')['files']:
 p=Path(e['path']);p=p if p.is_absolute() else S/p;assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256'];add(p,e['role'] if e['role'].startswith('model_') else 'source_pilot_bound_dependency')
for arm in rd(R/'protocol.json')['arms']:
 for n in ('step_120.pt','step_120_receipt.json','training_history.json'):add(S/'results/runs'/arm/n,'continuation_source')
 for p in sorted((S/'results/predictions'/arm).glob('*.json')):add(p,'pilot_stage120_raw_output')
for p in ('results/summary.json','review/numeric_audit.json','review/end_to_end_completion.json'):add(S/p,'pilot_completed_source')
add(Path(rd(R/'protocol.json')['runtime_python']),'runtime_python')
auditfiles=[{'path':p,'sha256':sha(R/p)} for p in ('review/audit_long.py','review/index.html','review/viewer.js','review/historical_metric_reconciliation.json','review/pilot_visual_cases.json')]
(R/'review/audit_source_binding.json').write_text(json.dumps({'scope':'same-author local numeric/file audit and read-only result display, separate from training binding','files':auditfiles,'tests':'review/audit_fixture_tests.json'},ensure_ascii=False,indent=2),encoding='utf-8')
b={'state':'frozen_before_long_continuation','time':datetime.now(timezone.utc).isoformat(),'files':list(files.values()),'nominal_new_updates':3240,'max_new_optimizer_starts_including_manual_replay':3480,'new_generation_max':552,'source120_steps_each_reused':120,'real_preflight_updates':0,'artificial_preflight_updates':3,'no_model_or_threshold_selection':True}
(R/'binding.json').write_text(json.dumps(b,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'binding_sha256':sha(R/'binding.json'),'bound_files':len(files),'audit_source_binding_sha256':sha(R/'review/audit_source_binding.json'),'new_updates':3240,'new_generation_max':552}))
