from pathlib import Path
import sys,json,hashlib,importlib.util,importlib.metadata,ast,datetime,shutil
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'code'));from runtime import *
assert read(ROOT/'review/preflight.json')['state']=='preflight_pass'
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
# Verify that learning functions were reused byte-for-AST without an unregistered training mechanism.
old=Path(P['reference_root'])/'code/common.py';fa={x.name:ast.dump(x,include_attributes=False) for x in ast.parse(old.read_text(encoding='utf-8')).body if isinstance(x,ast.FunctionDef)};fb={x.name:ast.dump(x,include_attributes=False) for x in ast.parse((ROOT/'code/common.py').read_text(encoding='utf-8')).body if isinstance(x,ast.FunctionDef)};same=['load_model','target_text','prepare','prepare_record','update','load_trainable','optimizer','scaler','frozen_value_sha','canonical_frozen_name'];assert all(fa[k]==fb[k] for k in same)
dump(ROOT/'review/learning_implementation_reuse.json',{'state':'AST_equal','reference':str(old),'functions':same,'only_common_mutation':'new-root write boundary assertion in atomic JSON output','configuration_changes':'equal step60 continuation, shared source fold0, lr5e-5; data replacement is only between-arm learning difference'})
dump(ROOT/'review/user_authorization.json',{'latest_user_message':'我已标注完毕','prior_authorization':'可以，，继续完成项目; GPU allowed; D:\\classification storage allowed','question_answered':'48候选完整找全每图所有涡旋，并明确无目标或不确定，保留原24训练/12开发/12测试分区','new_root':str(ROOT),'new_trial_budget':120,'no_annotation_changes_by_program':True,'time':utc()})
versions={};runtime_files=[]
for package in ['torch','transformers','accelerate','bitsandbytes','peft','numpy','PIL']:
 spec=importlib.util.find_spec(package)
 if spec and spec.origin and Path(spec.origin).is_file():runtime_files.append(Path(spec.origin))
 distribution='Pillow' if package=='PIL' else package
 try:versions[package]=importlib.metadata.version(distribution)
 except importlib.metadata.PackageNotFoundError:versions[package]='from signed local deps'
runtime_files.append(Path(sys.executable));dump(ROOT/'review/runtime_versions.json',{'python':sys.version,'executable':sys.executable,'packages':versions,'device':gpu(),'core_entry_files_only_not_all_runtime_binaries':True})
assets=read(Path(P['source_smoke_root'])/'asset_manifest.json');assert assets['revision']==P['revision'];external=[]
for e in assets['entries']:
 f=Path(P['model_path'])/e['name'];assert f.stat().st_size==e['bytes'] and digest(f)==e['sha256'],str(f);external.append(f)
external += [Path(P['source_smoke_root'])/'asset_manifest.json',Path(P['source_adapter']['path']),old]+runtime_files
for r in all_train():external.append(Path(r['path']))
for r in read(ROOT/'data/snapshot/candidates.json')['records']:external.append(Path(r['path']))
local=list((ROOT/'code').glob('*.py'))+list((ROOT/'data').rglob('*'))+list((ROOT/'deps').rglob('*'))+[ROOT/'protocol.json',ROOT/'实验说明.md',ROOT/'prepare.py',ROOT/'implement.py',ROOT/'implement_audit.py',ROOT/'freeze.py']
local += [ROOT/'review'/x for x in ['preflight.json','annotation_acceptance.json','source_selection.json','learning_implementation_reuse.json','user_authorization.json','runtime_versions.json']]
files=[]
for p in sorted(set([f.resolve() for f in external+local if f.is_file()]),key=str):files.append({'path':str(p),'bytes':p.stat().st_size,'sha256':digest(p),'scope':'local_frozen' if p.is_relative_to(ROOT) else 'external_read_only'})
b={'state':'frozen_before_formal_training','files':files,'source_adapter_sha256':P['source_adapter']['adapter_state_sha256'],'canonical_frozen_base_sha256':read(ROOT/'review/preflight.json')['frozen_state_sha256'],'actual_preflight_artificial_updates':3,'formal_update_limit':120,'generation_limit':60,'human_snapshot_sha256':digest(ROOT/'data/snapshot/annotations.json'),'mutable_live_annotations_not_bound':True,'created_utc':utc()};dump(ROOT/'binding.json',b)
assert verify_binding()==digest(ROOT/'binding.json');dump(ROOT/'review/binding_verification.json',{'state':'PASS','files':len(files),'binding_sha256':digest(ROOT/'binding.json'),'time':utc()});dump(ROOT/'review/work_status.json',{'state':'preflight_and_binding_pass_formal_launch_pending','actual_artificial_updates':3,'actual_real_updates':0,'binding_sha256':digest(ROOT/'binding.json'),'new_annotations':read(ROOT/'review/annotation_acceptance.json')['partitions'],'entire_project_complete':False});dump(ROOT/'launch.json',{'python':sys.executable,'command':[sys.executable,'-B',str(ROOT/'code/driver.py')],'root':str(ROOT),'stdout':str(ROOT/'logs/driver_stdout.log'),'stderr':str(ROOT/'logs/driver_stderr.log'),'training_stdout':str(ROOT/'logs/train_stdout.log'),'training_stderr':str(ROOT/'logs/train_stderr.log'),'binding_sha256':digest(ROOT/'binding.json'),'managed_launch':True,'created_utc':utc()})
print(json.dumps({'event':'binding_verify_pass','files':len(files),'binding_sha256':digest(ROOT/'binding.json'),'actual_artificial_updates':3,'formal_updates_before_launch':0},ensure_ascii=False))
