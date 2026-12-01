from common import *
from status_io import publish
from development_loss import evaluate_development_loss
import traceback,shutil
from transformers import StoppingCriteria,StoppingCriteriaList

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def journal(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()] if path.exists() else []
def main():
 binding=verify_binding(full=True);pre=read(ROOT/'review/preflight.json');assert pre['state']=='PASS'
 assert pre['protocol_sha256']==sha(ROOT/'protocol.json') and pre['common_sha256']==sha(ROOT/'code/common.py')
 resume='--resume' in sys.argv;launch=read(ROOT/'launch.json');attempt=launch['attempt'];ledger=ROOT/'results/optimizer_journal.jsonl';genledger=ROOT/'results/generation_journal.jsonl'
 if not resume:assert not ledger.exists() and not (ROOT/'results/stages.lock.json').exists()
 else:
  assert launch.get('previous_failed_exit_receipt') and read(launch['previous_failed_exit_receipt'])['exit_code']!=0
  assert not genledger.exists(),'Do not silently resume a partially generated curve; preserve raw calls and audit before generation recovery'
  assert not (ROOT/'results/development_loss_journal.jsonl').exists(),'Preserve partial development forwards for explicit audit before recovery'
 previous=journal(ledger);started=sum(z['event']=='started' for z in previous);completed=sum(z['event']=='completed' for z in previous)
 status={'state':'loading','pid':os.getpid(),'time':utc(),'binding_sha256':binding,'attempt':attempt,'new_optimizer_updates_started':started,'new_optimizer_updates_completed':completed,'new_generations_started':0,'new_generations_completed':0,'prior_trajectory_updates':3600,'absolute_final_step':2400}
 publish(status);start=time.perf_counter()
 def limits():
  assert shutil.disk_usage(ROOT).free>=20*2**30,'D disk free floor'
  assert sum(p.stat().st_size for d in ('results','logs') for p in (ROOT/d).rglob('*') if p.is_file())<=4*2**30,'new disk bound'
  assert time.time()-launch['initial_started_unix']<P['budget']['wall_seconds_max'],'wall bound12h including recovery attempts'
 select_arm('B_knowledge');model,proc,info=load_model();warm_frozen(model,proc)
 assert state_sha(trainable(model))==pre['initial_adapter_sha256']
 base_raw=frozen_sha(model);base_numeric=frozen_value_sha(model)
 assert base_raw==pre['frozen_training_raw_sha256'] and base_numeric==pre['frozen_numeric_sha256']
 dump(ROOT/'results'/('initialization_attempt_%d.json'%attempt),{'initial_adapter_sha256':state_sha(trainable(model)),'frozen_training_raw_sha256':base_raw,'frozen_numeric_sha256':base_numeric,'model_info':info,'time':utc()})
 train=read(ROOT/'data/train.json')['records'];evalr=read(ROOT/'data/eval_inputs.json')['records'];byid={r['id']:r for r in train};plan=read(ROOT/'data/order.json')['ids_by_update'];refs=read(ROOT/'data/input_manifest.json')['arms'];sources=read(ROOT/'data/continuation_sources.json')['sources'];indexpath=ROOT/'results/checkpoint_index.json';idx=read(indexpath)['records'] if indexpath.exists() else []
 assert all('boxes' not in r for r in evalr) and {d for r in train for d in r['dates']}.isdisjoint(d for r in evalr for d in r['dates'])
 for ai,arm in enumerate(P['arms']):
  limits();ph=select_arm(arm);source=next(s for s in sources if s['arm']==arm)
  options=[x for x in idx if x['arm']==arm];latest=max(options,key=lambda z:(z['step'],z['attempt'])) if options else None
  ckpath=Path(latest['path']) if latest else Path(source['path']);expected=latest['file_sha256'] if latest else source['sha256'];assert sha(ckpath)==expected
  ck=torch.load(ckpath,map_location='cpu',weights_only=False);begin=ck['step'];assert 1200<=begin<=2400 and ck['initial_adapter_sha256']==pre['initial_adapter_sha256'] and ck['frozen_state_sha256']==base_raw
  assert ck['fold']==ai and state_sha(ck['adapter'])==(latest['adapter_state_sha256'] if latest else source['adapter_state_sha256'])
  opt=optimizer(model);scale=scaler();restore(model,opt,scale,ck)
  assert all(int(v['step'])==begin for v in opt.state_dict()['state'].values());del ck
  ref={x['id']:x for x in refs[arm] if x['split']=='train'};cache={};restored_rng=rng_state()
  status.update(state='preparing_training_inputs',arm=arm,absolute_step=begin);publish(status)
  if begin<2400:
   for r in train:
    e=prepare_record(proc,r,True);assert e['input_sha256']==ref[r['id']]['input_sha256'] and e['target']==ref[r['id']]['target'];cache[r['id']]=e
  assert equal_tree(restored_rng,rng_state()),'Input caching unexpectedly consumed restored RNG'
  out=ROOT/'results/runs'/arm;out.mkdir(parents=True,exist_ok=True);torch.cuda.reset_peak_memory_stats()
  for step in range(begin+1,2401):
   limits() if step%50==0 else None
   assert status['new_optimizer_updates_started']<P['budget']['new_optimizer_start_limit_including_manual_recovery']
   ids=plan[step-1];status.update(state='training',arm=arm,absolute_step_started=step);status['new_optimizer_updates_started']+=1;publish(status)
   append_ledger(ledger,{'event':'started','attempt':attempt,'arm':arm,'absolute_step':step,'ids':ids,'groups':[byid[i]['group_id'] for i in ids],'input_sha256':[cache[i]['input_sha256'] for i in ids],'prompt_sha256':ph,'time':utc()})
   t=time.perf_counter();row=update(model,opt,scale,[cache[i] for i in ids]);torch.cuda.synchronize();row.update(attempt=attempt,arm=arm,step=step,ids=ids,seconds=time.perf_counter()-t,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
   append_ledger(ledger,{'event':'completed',**row,'time':utc()});status['new_optimizer_updates_completed']+=1
   status.update(absolute_step_completed=step,last_loss=row['loss'],elapsed_seconds=time.perf_counter()-start,peak_reserved_MiB=row['peak_reserved_MiB']);publish(status)
   if step in P['training']['checkpoints']:
    assert all(torch.isfinite(v).all() for v in trainable(model).values())
    cp=out/('step_%04d_attempt_%d.pt'%(step,attempt));assert not cp.exists()
    rec=save_checkpoint(cp,model,opt,scale,ai,step,base_raw,pre['initial_adapter_sha256'],sha(ROOT/'data/order.json'));rec.update(arm=arm,attempt=attempt,prompt_sha256=ph,continuation_source_sha256=source['sha256']);idx.append(rec);dump(indexpath,{'records':idx});dump(cp.with_suffix('.receipt.json'),rec)
   if step%25==0:print(json.dumps({'event':'training_progress','arm':arm,'absolute_step':step,'new_updates_completed':status['new_optimizer_updates_completed'],'loss':row['loss'],'seconds':row['seconds']}),flush=True)
  assert frozen_sha(model)==base_raw and frozen_value_sha(model)==base_numeric
  rows=journal(ledger);chosen={z['step']:z for z in rows if z['event']=='completed' and z['arm']==arm};assert set(range(1201,2401))<=set(chosen)
  hist=read(Path(P['source_long_root'])/'results/runs'/arm/'training_history.json')+[chosen[z] for z in range(1201,2401)]
  dump(out/'training_history.json',hist);dump(out/'run_status.json',{'state':'training_complete','absolute_step':2400,'prior_updates':1200,'new_unique_updates':1200,'actual_new_starts':sum(z['event']=='started' and z['arm']==arm for z in rows),'base_unchanged':True,'time':utc()})
  model.zero_grad(set_to_none=True);del opt,scale,cache;torch.cuda.empty_cache();print(json.dumps({'event':'arm_training_complete','arm':arm,'absolute_step':2400}),flush=True)
 # Every fixed stage across every arm is locked before any new developmental generation.
 locked=[]
 for step in P['evaluation']['new_stages']:
  for arm in P['arms']:
   rec=max((z for z in idx if z['arm']==arm and z['step']==step),key=lambda z:z['attempt']);assert sha(rec['path'])==rec['file_sha256'];locked.append(rec)
 lock={'state':'all6_development_stage_checkpoints_locked','binding_sha256':binding,'stages':locked,'new_generation_calls_before_lock':0,'nominal_new_unique_updates':3600,'actual_new_update_starts':status['new_optimizer_updates_started'],'actual_new_update_completions':status['new_optimizer_updates_completed'],'prior_trajectory_updates':3600,'time':utc()}
 assert not (ROOT/'results/stages.lock.json').exists();dump(ROOT/'results/stages.lock.json',lock);locksha=sha(ROOT/'results/stages.lock.json')
 model.gradient_checkpointing_disable();model.zero_grad(set_to_none=True);model.eval()
 evaluate_development_loss(model,proc,locked,sources,base_numeric)
 class WallStop(StoppingCriteria):
  def __init__(self):self.t=time.perf_counter();self.hit=False
  def __call__(self,input_ids,scores,**kw):self.hit=time.perf_counter()-self.t>=90;return self.hit
 for rec in locked:
  limits();arm=rec['arm'];step=rec['step'];select_arm(arm);ck=torch.load(rec['path'],map_location='cpu',weights_only=False)
  assert sha(rec['path'])==rec['file_sha256'] and ck['step']==step and ck['order_sha256']==sha(ROOT/'data/order.json')
  load_trainable(model,ck['adapter']);del ck;assert state_sha(trainable(model))==rec['adapter_state_sha256'];model.zero_grad(set_to_none=True);model.eval()
  out=ROOT/'results/predictions'/('step_%04d'%step)/arm;out.mkdir(parents=True);ref={z['id']:z for z in refs[arm] if z['split']=='evaluation'}
  for r in sorted(evalr,key=lambda z:z['id']):
   limits();assert status['new_generations_started']<276
   e=prepare_record(proc,r,False);assert e['input_sha256']==ref[r['id']]['input_sha256'];inp={k:v.cuda() for k,v in e['inputs'].items()};stop=WallStop()
   status['new_generations_started']+=1;status.update(state='generating_development_curve',arm=arm,absolute_step=step,current_id=r['id']);publish(status)
   append_ledger(genledger,{'event':'started','arm':arm,'step':step,'id':r['id'],'input_sha256':e['input_sha256'],'checkpoint_sha256':rec['file_sha256'],'time':utc()})
   torch.cuda.synchronize();t=time.perf_counter()
   with torch.inference_mode():g=model.generate(**inp,max_new_tokens=160,do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
   torch.cuda.synchronize();tok=g[:,inp['input_ids'].shape[1]:];raw=proc.batch_decode(tok,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
   row={'id':r['id'],'filename':r['filename'],'arm':arm,'step':step,'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'raw_output':raw,'generated_tokens':int(tok.shape[1]),'token_cap_hit':tok.shape[1]>=160,'wall_stop_hit':stop.hit,'seconds':time.perf_counter()-t,'checkpoint_file_sha256':rec['file_sha256'],'adapter_sha256':rec['adapter_state_sha256'],'binding_sha256':binding,'stages_lock_sha256':locksha,'optimizer_updates_during_generation':0}
   dump(out/(r['id']+'.json'),row);append_ledger(genledger,{'event':'completed','arm':arm,'step':step,'id':r['id'],'output_sha256':sha(out/(r['id']+'.json')),'time':utc()});status['new_generations_completed']+=1;publish(status)
   if status['new_generations_completed']%10==0:print(json.dumps({'event':'development_generations','completed':status['new_generations_completed'],'arm':arm,'step':step}),flush=True)
   del inp,e,g,tok;torch.cuda.empty_cache()
  terminal={'arm':arm,'step':step,'adapter_sha256':state_sha(trainable(model)),'frozen_numeric_sha256':frozen_value_sha(model),'any_grad_present':any(p.grad is not None for p in model.parameters()),'time':utc()}
  assert terminal['adapter_sha256']==rec['adapter_state_sha256'] and terminal['frozen_numeric_sha256']==base_numeric and not terminal['any_grad_present'];dump(out/'terminal.json',terminal)
 assert status['new_generations_started']==status['new_generations_completed']==276
 assert verify_binding(full=False)==binding
 status.update(state='computations_complete_pending_local_audit',finished_utc=utc(),new_unique_training_steps=3600,prior_training_steps=3600,development_predictions_new=276,development_predictions_previous_reused=690,elapsed_seconds=time.perf_counter()-start);publish(status);dump(ROOT/'results/computation_receipt.json',status)
 print(json.dumps({'event':'computations_complete','new_updates_started':status['new_optimizer_updates_started'],'new_updates_completed':status['new_optimizer_updates_completed'],'new_generations':276}),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  fail={'state':'failed','pid':os.getpid(),'time':utc(),'error':repr(e),'traceback':traceback.format_exc(),'gpu':gpu()};dump(ROOT/'results'/('failure_%d.json'%os.getpid()),fail)
  publish({'state':'failed','error':repr(e),'pid':os.getpid()})
  traceback.print_exc();sys.exit(1)
