from pathlib import Path
import json,hashlib,sys,shutil,ast,datetime
new=Path(sys.argv[1]);old=Path(sys.argv[2])
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
binding=json.loads((old/'binding.json').read_text(encoding='utf-8'))
assert json.loads((old/'results/training_exit.json').read_text(encoding='utf-8'))['exit_code']==1
journal=[json.loads(s) for s in (old/'results/optimizer_journal.jsonl').read_text(encoding='utf-8').splitlines()];started=[r for r in journal if r['event']=='started'];done=[r for r in journal if r['event']=='completed'];assert len(started)==len(done)==10
for e in binding['files']:
 f=old/e['path'];assert sha(f)==e['sha256'];dst=new/e['path'];dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dst)
source_json=new/'protocol.json';p=json.loads(source_json.read_text(encoding='utf-8'))
p['recovery_history']={'reason':'WinError5 at atomic status replace after completed update10; no checkpoint before20. Original root and exit1 records preserved. Only robust status-write retry changed; all learning settings unchanged.','failed_root':str(old),'failed_source_binding_sha256':sha(old/'binding.json'),'failed_journal_path':str(old/'results/optimizer_journal.jsonl'),'failed_journal_sha256':sha(old/'results/optimizer_journal.jsonl'),'prior_actual_optimizer_updates':10,'replay_required':10,'actual_optimizer_update_limit_all_attempts':190,'preflight_reused_from':str(old/'review/preflight.json'),'preflight_source_sha256':sha(old/'review/preflight.json'),'new_preflight_optimizer_updates':0}
dump(source_json,p);dump(new/'data/io_recovery_history.json',p['recovery_history'])
common=new/'code/common.py';s=common.read_text(encoding='utf-8')
oldline=" tmp=p.with_suffix(p.suffix+'.writing');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)"
# The original line also contains p=Path and mkdir, replace only the suffix/write/replace segment.
part="tmp=p.with_suffix(p.suffix+'.writing');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)"
assert s.count(part)==1
s=s.replace(part,"tmp=p.with_name(p.name+'.writing.'+str(os.getpid()));tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')\n for attempt in range(40):\n  try:os.replace(tmp,p);break\n  except PermissionError:\n   if attempt==39:raise\n   time.sleep(0.05)")
common.write_text(s,encoding='utf-8')
driver=new/'code/driver.py';s=driver.read_text(encoding='utf-8');part="tmp=p.with_suffix('.writing');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(tmp,p)";assert s.count(part)==1
s=s.replace(part,"tmp=p.with_name(p.name+'.writing.'+str(os.getpid()));tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')\n for attempt in range(40):\n  try:os.replace(tmp,p);break\n  except PermissionError:\n   if attempt==39:raise\n   time.sleep(0.05)");driver.write_text(s,encoding='utf-8')
# Prove no model or learning function differs from failed attempt.
def functions(path):return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf-8-sig')).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
a=functions(old/'code/common.py');b=functions(common);assert set(a)==set(b) and all(a[k]==b[k] for k in a if k!='dump')
assert (new/'code/train.py').read_bytes()==(old/'code/train.py').read_bytes() and (new/'code/evaluate.py').read_bytes()==(old/'code/evaluate.py').read_bytes()
# Additional independent replay audit; no change to scoring or original data checks.
aud=new/'review/audit_results.py';s=aud.read_text(encoding='utf-8');needle=" train_audit=[]";assert s.count(needle)==1
extra=""" recovery=read(ROOT/'data/io_recovery_history.json');assert sha(recovery['failed_journal_path'])==recovery['failed_journal_sha256']
 failed=[json.loads(x) for x in Path(recovery['failed_journal_path']).read_text(encoding='utf-8').splitlines()];failed_done=[r for r in failed if r['event']=='completed'];assert len(failed_done)==10
 current={(r['fold'],r['step']):r for r in done};replay_error=0.0
 for r in failed_done:
  got=current[r['fold'],r['step']];assert r['ids']==got['ids'] and r['image_weights']==got['image_weights'];replay_error=max(replay_error,abs(r['loss']-got['loss']))
 assert replay_error<=1e-6 and len(done)+len(failed_done)==190
 dump(ROOT/'review/replay_execution_audit.json',{'prior_updates':10,'this_attempt_updates':180,'total_actual_updates':190,'logical_final_updates':180,'replayed_steps':10,'replay_loss_max_abs_difference':replay_error})
 train_audit=[]"""
s=s.replace(needle,extra);aud.write_text(s,encoding='utf-8')
for q in list((new/'code').glob('*.py'))+[aud]:ast.parse(q.read_text(encoding='utf-8-sig'))
sys.path.insert(0,str(new/'code'));import common as module
original_replace=module.os.replace;calls=[]
def busy_twice(a,b):
 calls.append(1)
 if len(calls)<3:raise PermissionError('synthetic Windows sharing violation')
 return original_replace(a,b)
try:module.os.replace=busy_twice;module.dump(new/'review/io_retry_fixture.json',{'test':'exact_content','optimizer_updates':0})
finally:module.os.replace=original_replace
assert len(calls)==3 and json.loads((new/'review/io_retry_fixture.json').read_text())['test']=='exact_content'
dump(new/'review/io_repair_checks.json',{'status_retry_fixture_pass':True,'retry_calls':3,'all_learning_functions_AST_identical':True,'train_and_eval_files_byte_identical':True,'preflight_reused_no_new_updates':True,'original_root_preserved':str(old),'old_binding_sha256':sha(old/'binding.json'),'actual_update_cap':190})
files=[f for folder in ['code','data','deps'] for f in (new/folder).rglob('*') if f.is_file() and '__pycache__' not in f.parts and f.suffix!='.pyc']+[new/'protocol.json',new/'review/preflight.json',new/'review/input_precheck.json',aud,new/'review/io_repair_checks.json']
entries=[{'path':f.relative_to(new).as_posix(),'bytes':f.stat().st_size,'sha256':sha(f)} for f in sorted(files)];dump(new/'binding.json',{'state':'IO_repair_frozen_before_replay','files':entries,'parent_failed_binding_sha256':sha(old/'binding.json'),'no_learning_change_from_parent':True,'logical_updates':180,'actual_update_limit_all_attempts':190,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
dump(new/'review/work_status.json',{'state':'ready_for_IO_repair_launch','formal_prior_actual_updates':10,'logical_updates_to_execute':180,'total_actual_cap':190,'binding_sha256':sha(new/'binding.json')});dump(new/'review/milestones.json',{'events':[]})
(new/'review/后续检查说明.md').write_text('本目录是已批准多目标均衡训练的单独受签IO恢复尝试。原目录D:/classification/大模型多目标均衡后训练_20261023在完成10步后状态文件os.replace触发WinError5，原进程已exit1，未到step20保存点，所有日志和冻结源保留。仅dump增加短暂PermissionError重试与唯一临时文件名；所有学习函数AST及train/eval文件与失败尝试完全相同。预检沿用原通过记录，不新增优化。\n从同一初始化重放10步，完成逻辑180步；累计实际正式更新上限190，其中重放10，人工预检总3。不要隐去原失败或重复启动。新39次生成，原始对照复用。严格保持原3fold、seed26、60步、GT数量加权和全部规则。全部final锁后统一评估；实际190步在review/replay_execution_audit.json逐项核对，旧10步loss需与重放相符。\n先读launch/process及results/pipeline_status、train_status/eval_status、各fold/run_status与日志。绑定文件冻结不可改；报告/审计扩展可在review单独签名。原failed根与旧63.53/74.42结果只读，勿删。完成本地数值及6病例实际读图、复现清单后停止。不是独立P2或整个项目完成。\n',encoding='utf-8')
dump(old/'review/io_recovery_pointer.json',{'new_root':str(new),'source_binding_sha256':sha(old/'binding.json'),'new_binding_sha256':sha(new/'binding.json'),'failed_actual_updates':10,'replayed_budget_explicit':True,'old_results_unchanged':True})
print(json.dumps({'new_root':str(new),'binding_sha256':sha(new/'binding.json'),'files':len(entries),'prior_actual_updates':10,'actual_total_limit':190,'learning_unchanged':True},ensure_ascii=True))
