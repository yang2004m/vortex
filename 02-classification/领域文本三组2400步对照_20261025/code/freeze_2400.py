from pathlib import Path
import json,hashlib,subprocess,sys,shutil,ast
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
assert not (R/'binding.json').exists() and not (R/'launch.json').exists()
P=rd(R/'protocol.json');S=Path(P['source_long_root']);pre=rd(R/'review/preflight.json');assert pre['state']=='PASS' and rd(R/'review/preflight_exit.json')['exit_code']==0
assert pre['real_optimizer_updates']==0 and pre['artificial_optimizer_updates_started']==pre['artificial_optimizer_updates_completed']==3 and pre['artificial_generations']==0
assert pre['protocol_sha256']==sha(R/'protocol.json') and pre['common_sha256']==sha(R/'code/common.py')==sha(S/'code/common.py')
assert len(pre['source1200_states'])==3 and all(all(z['roundtrip_exact'].values()) and z['strict_144_keys'] for z in pre['source1200_states'])
assert rd(R/'review/control_fixture_tests.json')['state']=='PASS'
for f in list((R/'code').glob('*.py'))+list((R/'review').glob('*.py')):ast.parse(f.read_text(encoding='utf-8-sig'),filename=str(f))
# Reject accidental literal-backslash report separators before freezing the audit.
tree=ast.parse((R/'review/audit_2400.py').read_text(encoding='utf-8-sig'))
for node in ast.walk(tree):
 if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr=='join' and isinstance(node.func.value,ast.Constant):
  assert node.func.value.value!='\\n','Report joins must use actual newlines'
fixture=subprocess.run([P['runtime_python'],'-B',str(R/'review/audit_2400.py'),'--test'],capture_output=True,text=True);assert fixture.returncode==0,fixture.stderr
fixtures=json.loads(fixture.stdout);assert fixtures['state']=='PASS';put(R/'review/audit_fixture_tests.json',fixtures)
setup=rd(R/'review/setup_receipt.json');setup.update(state='preflight_PASS_ready_to_freeze',preflight_protocol_sha256=pre['protocol_sha256'],source1200_states=pre['source1200_states']);put(R/'review/setup_receipt.json',setup)
files={}
def add(path,role='frozen_training_input',relative=False):
 q=Path(path).resolve();assert q.is_file(),str(q);key=str(q)
 if key in files:
  assert q.stat().st_size==files[key]['bytes'];return
 entry={'path':q.relative_to(R).as_posix() if relative else str(q),'bytes':q.stat().st_size,'sha256':sha(q),'role':role}
 if key in files:assert files[key]['sha256']==entry['sha256']
 else:files[key]=entry
old=rd(S/'binding.json');assert sha(S/'binding.json')==P['source_long_binding_sha256']
for e in old['files']:
 q=Path(e['path']);q=q if q.is_absolute() else S/q;assert q.stat().st_size==e['bytes'] and sha(q)==e['sha256'],str(q)
 files[str(q.resolve())]={'path':str(q.resolve()),'bytes':e['bytes'],'sha256':e['sha256'],'role':e['role']}
for dirname in ('code','data','deps','web'):
 for f in sorted((R/dirname).rglob('*')):
  if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc':add(f,relative=True)
for rel in ('protocol.json','README_训练说明.md','review/setup_receipt.json','review/preflight.json','review/source_preflight.json','review/control_fixture_tests.json','review/journal_fixture_tests.json'):add(R/rel,relative=True)
for rel in ('binding.json','protocol.json','data/order.json','review/completion_receipt.json','review/numeric_audit.json','review/visual_acceptance.json','review/completion_manifest_seal.json','results/summary.json','results/stages.lock.json'):
 add(S/rel,role='source_provenance')
for arm in P['arms']:add(S/'results/runs'/arm/'training_history.json',role='source_history')
for z in rd(R/'data/continuation_sources.json')['sources']:
 add(z['path'],role='source_checkpoint1200');add(z['source_receipt_path'],role='source_checkpoint_receipt')
for z in rd(R/'data/baseline_stage_outputs.json')['records']:
 add(z['path'],role='cached_raw_output');add(z['checkpoint_path'],role='cached_source_checkpoint')
 assert files[str(Path(z['path']).resolve())]['sha256']==z['sha256'] and files[str(Path(z['checkpoint_path']).resolve())]['sha256']==z['checkpoint_sha256']
# Auditing/viewer may be repaired separately with old error/source retained; they are not hidden training edits.
review_files=['review/audit_2400.py','review/index.html','review/viewer.js','review/journal_view_server.py','review/pilot_visual_cases.json','review/historical_metric_reconciliation.json','review/audit_development_loss.py','review/review_setup_2400.py']
put(R/'review/audit_source_binding.json',{'scope':'Same-author numeric/file audit and read-only viewer, separate from training binding','files':[{'path':n,'sha256':sha(R/n)} for n in review_files],'tests':'review/audit_fixture_tests.json'})
binding={'state':'FROZEN_AFTER_PREFLIGHT_PASS','time':datetime.now(timezone.utc).isoformat(),'files':list(files.values()),'nominal_new_updates':3600,'max_new_optimizer_starts_including_manual_replay':3840,'new_generation_max':276,'source1200_steps_each_reused':1200,'old_generations_bound_for_reuse':690,'real_preflight_updates':0,'artificial_preflight_updates':3,'no_model_or_threshold_selection':True}
assert shutil.disk_usage(R).free>=20*2**30;put(R/'binding.json',binding)
receipt={'state':'PASS','binding_sha256':sha(R/'binding.json'),'binding_items':len(files),'protocol_sha256':sha(R/'protocol.json'),'common_sha256':sha(R/'code/common.py'),'numerical_common_same_as_source':True,'preflight_sha256':sha(R/'review/preflight.json'),'actual_preflight_synthetic_updates':3,'real_preflight_updates':0,'preflight_generations':0,'audit_fixtures':fixtures,'free_disk_GiB':shutil.disk_usage(R).free/2**30,'original_source_binding_sha256':sha(S/'binding.json'),'extra_training_not_started_yet':True,'time':datetime.now(timezone.utc).isoformat()};put(R/'review/freeze_receipt.json',receipt);print(json.dumps(receipt))
