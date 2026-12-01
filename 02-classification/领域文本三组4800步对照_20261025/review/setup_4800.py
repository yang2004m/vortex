from pathlib import Path
import json,shutil,hashlib,random,difflib,ast
from datetime import datetime,timezone
N=Path(__file__).resolve().parents[1];S=N.parent/'领域文本长程预算对照_20261024';Pilot=N.parent/'领域文本辅助定位验证_20261024'
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).parent.mkdir(parents=True,exist_ok=True);Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def txt(p,v):Path(p).write_text(v,encoding='utf-8')
assert not (N/'binding.json').exists() and not (N/'launch.json').exists()
assert sha(S/'binding.json')=='bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b'
assert rd(S/'review/completion_receipt.json')['state']=='COMPLETE_NO_EXTRA_TRAINING_WAITING_FOR_USER'
for q in ['code','data','deps','web']:shutil.copytree(S/q,N/q,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
for q in ['logs','results','cache/hf','cache/torch','tmp']: (N/q).mkdir(parents=True,exist_ok=True)
P=rd(S/'protocol.json');P['date']='2026-10-25';P['experiment']='User-requested three-arm full-state continuation from1200 to fixed4800';P['authorization']='2026-10-25 human: 三种都进行4800的训练. This explicit request supersedes the earlier conditional2400 stop, for all three arms only.'
P['source_long_root']=str(S);P['source_pilot_root']=str(S);P['original_pilot_root']=str(Pilot);P['source_long_binding_sha256']=sha(S/'binding.json')
P['training'].update(updates_each=4800,final_step=4800,checkpoints=list(range(1400,4801,200)),source='Exact continuation of each corresponding fixed1200 full adapter/optimizer/scaler/RNG; original1200 steps are not repeated',paired_order='data/order.json')
P['evaluation'].update(stages=[120,300,600,900,1200,2400,3600,4800],new_stages=[2400,3600,4800],max_calls=414,previous_cached_predictions=690,checkpoint_selection='Fixed final4800, no best stage/threshold/seed chosen. All9 new states locked before any new generation.')
P['evaluation'].pop('pilot120_cached_predictions',None)
P['budget'].update(nominal_new_optimizer_updates=10800,new_optimizer_start_limit_including_manual_recovery=11280,continuation_start=1200,new_generation_max=414,wall_seconds_max=86400,new_disk_GiB=4,disk_free_floor_GiB=20,no_automatic_further_experiment=True,wall_includes_all_recovery_attempts=True)
P['decision']['endpoint']='fixed final4800, no recursive extension beyond4800 without new human instructions'
P['limitations'].append('This4800 follow-on was explicitly requested after viewing1200 results. Same46 known development images; no fresh-test claim. Old690 raw outputs are only reused after exact SHA/input/checkpoint binding.')
put(N/'protocol.json',P)
oldplan=rd(S/'data/order.json')['ids_by_update'];train=rd(N/'data/train.json')['records'];rng=random.Random(26);pool=[]
while len(pool)<4800*4:
 epoch=list(range(len(train)));rng.shuffle(epoch);pool.extend(epoch)
plan=[[train[j]['id'] for j in pool[i:i+4]] for i in range(0,4800*4,4)];assert plan[:1200]==oldplan
shutil.copy2(S/'data/order.json',N/'data/source_order_1200.json');put(N/'data/order.json',{'ids_by_update':plan,'first1200_exactly_equal_to_source':True,'all_arms_paired':True,'fixed_total_updates_each':4800,'algorithm':'Repeated seeded random.Random(26).shuffle of the unchanged275-record list; extend same sequence'})
lock=rd(S/'results/stages.lock.json');sources=[]
for arm in P['arms']:
 z=next(z for z in lock['stages'] if z['arm']==arm and z['step']==1200);assert sha(z['path'])==z['file_sha256']
 sources.append({'arm':arm,'path':z['path'],'sha256':z['file_sha256'],'adapter_state_sha256':z['adapter_state_sha256'],'source_step':1200,'source_order_sha256':sha(S/'data/order.json'),'source_protocol_sha256':sha(S/'protocol.json'),'source_receipt_path':str(Path(z['path']).with_suffix('.receipt.json')),'source_receipt_sha256':sha(Path(z['path']).with_suffix('.receipt.json'))})
put(N/'data/continuation_sources.json',{'source_long_binding_sha256':sha(S/'binding.json'),'sources':sources})
base=[];labels=rd(N/'data/eval_labels.json')['records'];pilot_src={z['arm']:z for z in rd(S/'data/continuation_sources.json')['sources']}
for step in [120,300,600,900,1200]:
 for arm in P['arms']:
  cp=pilot_src[arm] if step==120 else next(z for z in lock['stages'] if z['arm']==arm and z['step']==step)
  directory=Pilot/'results/predictions'/arm if step==120 else S/'results/predictions'/f'step_{step:04d}'/arm
  for r in labels:
   f=directory/(r['id']+'.json');out=rd(f);assert out['image_sha256']==r['sha256']
   expected=cp['sha256'] if step==120 else cp['file_sha256'];assert out['final_file_sha256' if step==120 else 'checkpoint_file_sha256']==expected
   base.append({'step':step,'arm':arm,'id':r['id'],'path':str(f),'sha256':sha(f),'checkpoint_path':cp['path'],'checkpoint_sha256':expected,'image_sha256':r['sha256'],'input_sha256':out['input_sha256']})
assert len(base)==690;put(N/'data/baseline_stage_outputs.json',{'records':base,'reuse_count':690,'no_regeneration':True})
shutil.copy2(S/'review/preflight.json',N/'review/source_preflight.json');shutil.copy2(S/'review/pilot_visual_cases.json',N/'review/pilot_visual_cases.json');shutil.copy2(S/'review/historical_metric_reconciliation.json',N/'review/historical_metric_reconciliation.json')
# Preserve exact numerical core. Only runner endpoints and progress I/O change.
assert sha(N/'code/common.py')==sha(S/'code/common.py')
run=(S/'code/run_long.py').read_text(encoding='utf-8-sig');before=run
repls=[("from common import *","from common import *\nfrom status_io import publish"),("prior_pilot_updates","prior_trajectory_updates"),("'prior_trajectory_updates':360","'prior_trajectory_updates':3600"),("'absolute_final_step':1200","'absolute_final_step':4800"),("dump(ROOT/'results/pipeline_status.json',status)","publish(status)"),("sum(p.stat().st_size for d in ('results','logs')","sum(p.stat().st_size for d in ('results','logs')"),("time.perf_counter()-start<P['budget']['wall_seconds_max']","time.time()-launch['initial_started_unix']<P['budget']['wall_seconds_max']"),("wall bound8h per authorized attempt","wall bound24h including recovery attempts"),("assert 120<=begin<=1200","assert 1200<=begin<=4800"),("if begin<1200:","if begin<4800:"),("range(begin+1,1201)","range(begin+1,4801)"),(";dump(out/'run_status.json',status)",""),("range(121,1201)","range(1201,4801)"),("'absolute_step':1200,'prior_updates':120,'new_unique_updates':1080","'absolute_step':4800,'prior_updates':1200,'new_unique_updates':3600"),("'absolute_step':1200}","'absolute_step':4800}"),("all12_development_stage_checkpoints_locked","all9_development_stage_checkpoints_locked"),("'nominal_new_unique_updates':3240","'nominal_new_unique_updates':10800"),("status['new_generations_started']<552","status['new_generations_started']<414"),("==552","==414"),("new_unique_training_steps=3240,prior_training_steps=360,development_predictions_new=552,development_predictions_pilot_reused=138","new_unique_training_steps=10800,prior_training_steps=3600,development_predictions_new=414,development_predictions_previous_reused=690"),("'new_generations':552","'new_generations':414")]
for old,new in repls:
 assert old in run,('Missing planned runner replacement',old)
 run=run.replace(old,new)
# Final immutable computation receipt replaces the virtual progress endpoint on disk.
run=run.replace("elapsed_seconds=time.perf_counter()-start);publish(status)","elapsed_seconds=time.perf_counter()-start);publish(status);dump(ROOT/'results/computation_receipt.json',status)")
run=run.replace("p=ROOT/'results/pipeline_status.json'\n  if p.exists():s=read(p);s.update(state='failed',error=repr(e));dump(p,s)","publish({'state':'failed','error':repr(e),'pid':os.getpid()})")
assert "dump(ROOT/'results/pipeline_status.json'" not in run and 'range(begin+1,4801)' in run
ast.parse(run);txt(N/'code/run_long.py',run);txt(N/'review/runner_diff_from1200.txt',''.join(difflib.unified_diff(before.splitlines(True),run.splitlines(True),fromfile='signed1200/run_long.py',tofile='new4800/run_long.py')))
txt(N/'code/status_io.py',"from pathlib import Path\nimport json,os,time\nR=Path(__file__).resolve().parents[1]\ndef publish(status):\n row=dict(status);row['observed_unix']=time.time()\n with (R/'results/state_journal.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\\n');f.flush();os.fsync(f.fileno())\n")
pre=(S/'code/preflight_long.py').read_text(encoding='utf-8-sig')
for old,new in [('review/pilot_preflight.json','review/source_preflight.json'),('len(plan)==1200','len(plan)==4800'),("c['step']==120 and","c['step']==1200 and"),("int(v['step'])==120 for","int(v['step'])==1200 for"),('optimizer_steps_all120','optimizer_steps_all1200'),('source120_states','source1200_states'),('all4800_training_presentations_date_excluded','all19200_training_presentations_date_excluded')]:
 assert old in pre,old;pre=pre.replace(old,new)
pre=pre.replace("assert set(z for ids in plan for z in ids)=={x['id'] for x in train}","assert set(z for ids in plan for z in ids)=={x['id'] for x in train}\n assert plan[:1200]==json.loads((ROOT/'data/source_order_1200.json').read_text(encoding='utf-8-sig'))['ids_by_update']")
pre=pre.replace("assert state_sha(c['adapter'])==s['adapter_state_sha256']","assert state_sha(c['adapter'])==s['adapter_state_sha256']\n  assert c['order_sha256']==s['source_order_sha256'] and c['protocol_sha256']==s['source_protocol_sha256']")
ast.parse(pre);txt(N/'code/preflight_long.py',pre)
# Supervisor claims an attempt atomically and preserves all prior failures.
sup=(S/'code/supervise_long.py').read_text(encoding='utf-8-sig')
sup=sup.replace("else:assert not resume","else:assert not resume\n claim=R/'results'/('supervisor_claim_attempt_%d.json'%attempt)\n with claim.open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'attempt':attempt,'time':time.time()},f)")
sup=sup.replace("'started_unix':time.time(),","'started_unix':time.time(),'initial_started_unix':old['initial_started_unix'] if prior else time.time(),")
ast.parse(sup);txt(N/'code/supervise_long.py',sup)
# Journal-only progress service never opens a mutable file written by the GPU worker.
server=(S/'review/journal_view_server.py').read_text(encoding='utf-8-sig')
server=server.replace("last.get('step',120)","last.get('step',1200)").replace("'prior_pilot_updates':360,'nominal_unique_new_updates':3240","'prior_trajectory_updates':3600,'nominal_unique_new_updates':10800").replace("('127.0.0.1',7951)","('127.0.0.1',7952)").replace("'port':7951","'port':7952")
server=server.replace("if ex.exists():","complete=root/'review/completion_receipt.json'\n if complete.exists():out['state']=read_json(complete)['state']\n if ex.exists():").replace("out['state']='computations_complete_pending_local_audit' if e['exit_code']==0 else 'failed';out['exit_code']=e['exit_code']","out['exit_code']=e['exit_code'];out['state']=out['state'] if complete.exists() else ('computations_complete_pending_local_audit' if e['exit_code']==0 else 'failed')")
# Before launch, the fixture/status entry point remains usable without importing torch.
server=server.replace("launch=launch if launch is not None else read_json(root/'launch.json')","launch=launch if launch is not None else (read_json(root/'launch.json') if (root/'launch.json').exists() else {'attempt':0,'supervisor_pid':0})")
ast.parse(server);txt(N/'review/journal_view_server.py',server)
html=(S/'review/index.html').read_text(encoding='utf-8-sig');js=(S/'review/viewer.js').read_text(encoding='utf-8-sig')
for old,new in [('120 → 1200','1200 → 4800'),('新增3240步，原360步完整复用','本轮新增10800步，原三组1200步完整复用'),('固定120/300/600/900/1200阶段','固定120/300/600/900/1200/2400/3600/4800阶段'),('长程验证报告.md','4800步验证报告.md')]:html=html.replace(old,new)
html=html.replace('<option>1200</option>','<option>1200</option><option>2400</option><option>3600</option><option selected>4800</option>')
js=js.replace("/ 3240；开发预测 ","/ 10800；开发预测 ").replace("/ 552。","/ 414。")
txt(N/'review/index.html',html);txt(N/'review/viewer.js',js)
put(N/'review/setup_receipt.json',{'state':'prepared_pending_preflight','time':datetime.now(timezone.utc).isoformat(),'human_authorization':'三种都进行4800的训练','root':str(N),'source_root':str(S),'source_binding_sha256':sha(S/'binding.json'),'source_complete_receipt_sha256':sha(S/'review/completion_receipt.json'),'new_updates_nominal':10800,'prior_trajectory_updates':3600,'fixed_end':4800,'source_start':1200,'first1200_order_exact':True,'all_arms_paired':True,'same_numerical_common_sha256':sha(N/'code/common.py'),'new_generations':414,'prior_outputs_bound_for_reuse':690,'no_earlier_conditional_gate':True,'originals_modified':False,'train_images':275,'development_images':46})
print(json.dumps({'state':'prepared_pending_preflight','root':str(N),'sources':3,'same_core_sha256':sha(N/'code/common.py'),'new_unique_updates':10800,'new_generations':414,'baseline_cache':690},ensure_ascii=True))
