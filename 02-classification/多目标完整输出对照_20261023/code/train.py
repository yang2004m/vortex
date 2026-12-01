from common import *
import traceback,shutil

def verify_binding():
 b=json.loads((ROOT/'binding.json').read_text(encoding='utf-8'))
 for e in b['files']:assert sha(ROOT/e['path'])==e['sha256'],e['path']
 return sha(ROOT/'binding.json')

def main():
 binding=verify_binding();pre=json.loads((ROOT/'review/preflight.json').read_text(encoding='utf-8'));assert pre['state']=='preflight_pass';assert not (ROOT/'results/finals.lock.json').exists()
 status={'state':'training_loading','started_utc':utc(),'pid':os.getpid(),'binding_sha256':binding,'optimizer_updates_started':0,'optimizer_updates_completed':0,'generation_calls':0,'gpu_before':gpu(),'arm':'boundary_only'};dump(ROOT/'results/train_status.json',status)
 start=time.perf_counter();model,proc,info=load_model();warm_frozen(model,proc);initial=trainable(model);initial_sha=state_sha(initial);base_sha=frozen_value_sha(model);assert initial_sha==pre['initial_adapter_sha256']==P['reference_initial_adapter_sha256'] and base_sha==pre['frozen_state_sha256']
 dump(ROOT/'results/initialization.json',{'initial_adapter_sha256':initial_sha,'frozen_state_sha256':base_sha,'model_info':info,'protocol_sha256':sha(ROOT/'protocol.json')});finals=[]
 coefficient_rows=json.loads((ROOT/'data/boundary_coefficients.json').read_text(encoding='utf-8'))['records'];inputref={r['id']:r for r in json.loads((ROOT/'data/original_input_manifest.json').read_text(encoding='utf-8'))['records']}
 ledger=ROOT/'results/optimizer_journal.jsonl'
 def journal(x):
  with ledger.open('a',encoding='utf-8') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
 for fold in [0,1,2]:
  out=ROOT/('results/fold_'+str(fold));out.mkdir(exist_ok=True);records=json.loads((ROOT/('data/train_fold_'+str(fold)+'.json')).read_text(encoding='utf-8'))['records'];evalr=json.loads((ROOT/('data/eval_fold_'+str(fold)+'.json')).read_text(encoding='utf-8'))['records'];held={r['group_id'] for r in evalr};assert all(r['group_id'] not in held and r['fold']!=fold for r in records)
  load_trainable(model,initial);seed_all(26);opt=optimizer(model);sc=scaler();order=plans(fold,records);static=json.loads((ROOT/('data/plan_fold_'+str(fold)+'.json')).read_text(encoding='utf-8'));assert order==static['ids_by_update'];order_sha=sha(ROOT/('data/plan_fold_'+str(fold)+'.json'));coeff=next(r['coefficients'] for r in coefficient_rows if r['arm']=='boundary_only' and r['fold']==fold)
  cache={r['id']:prepare_record(proc,r,True) for r in records};byid={r['id']:r for r in records}
  for ident,e in cache.items():
   assert e['input_sha256']==inputref[ident]['input_sha256'] and e['target']==inputref[ident]['target'] and e['boundary_events']==inputref[ident]['boundary_events'];e['boundary_coefficients']=coeff
  dump(out/'input_manifest.json',{'records':[{'id':r['id'],'group_id':r['group_id'],'input_sha256':cache[r['id']]['input_sha256'],'target':cache[r['id']]['target'],'boundary_events':cache[r['id']]['boundary_events'],'boundary_coefficients':coeff,'image_sha256':r['sha256'],'gt_count':len(r['boxes'])} for r in records]});history=[];torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
  for step,ids in enumerate(order,1):
   assert status['optimizer_updates_started']<180
   if time.perf_counter()-start>P['budget']['formal_wall_seconds_max']:raise TimeoutError('formal training limit')
   status.update(state='training',fold=fold,step_started=step);status['optimizer_updates_started']+=1;dump(ROOT/'results/train_status.json',status)
   journal({'event':'started','fold':fold,'step':step,'ids':ids,'groups':[byid[i]['group_id'] for i in ids],'input_sha256':[cache[i]['input_sha256'] for i in ids],'boundary_events':[cache[i]['boundary_events'] for i in ids],'boundary_coefficients':coeff,'time':utc()})
   torch.cuda.synchronize();t=time.perf_counter();row=update(model,opt,sc,[cache[i] for i in ids]);torch.cuda.synchronize();row.update(fold=fold,step=step,ids=ids,seconds=time.perf_counter()-t,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20);history.append(row);status['optimizer_updates_completed']+=1;journal({'event':'completed',**row,'time':utc()});status.update(step_completed=step,last_loss=row['loss'],last_ce=row['mean_ce'],last_boundary_loss=row['mean_boundary_loss'],elapsed_seconds=time.perf_counter()-start);dump(ROOT/'results/train_status.json',status)
   if step in [20,40,60]:receipt=save_checkpoint(out/('step_'+str(step)+'.pt'),model,opt,sc,fold,step,base_sha,initial_sha,order_sha);dump(out/('step_'+str(step)+'_receipt.json'),receipt)
   if step%10==0:print(json.dumps({'event':'training_progress','fold':fold,'step':step,'loss':row['loss'],'ce':row['mean_ce'],'boundary':row['mean_boundary_loss'],'updates_completed':status['optimizer_updates_completed']}),flush=True)
  assert frozen_value_sha(model)==base_sha
  final=out/'final.pt';shutil.copyfile(out/'step_60.pt',final);receipt.update(path=str(final),file_sha256=sha(final),arm='boundary_only');finals.append(receipt);dump(out/'training_history.json',history);dump(out/'run_status.json',{'state':'complete','fold':fold,'updates':60,'arm':'boundary_only','heldout_groups':sorted(held),'train_ids':[r['id'] for r in records],'base_unchanged':True,'final':receipt});del opt,sc,cache;model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
 assert status['optimizer_updates_started']==status['optimizer_updates_completed']==180
 lock={'state':'all_three_final60_locked','finals':finals,'initial_adapter_sha256':initial_sha,'frozen_state_sha256':base_sha,'binding_sha256':binding,'optimizer_updates':180,'locked_utc':utc(),'generation_calls_before_lock':0};dump(ROOT/'results/finals.lock.json',lock);status.update(state='training_complete',finished_utc=utc(),final_lock_sha256=sha(ROOT/'results/finals.lock.json'),elapsed_seconds=time.perf_counter()-start);dump(ROOT/'results/train_status.json',status);print(json.dumps({'event':'training_complete','updates':180,'seconds':status['elapsed_seconds']}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/train_failure_'+str(int(time.time()))+'.json'),{'state':'training_failed','error':repr(e),'traceback':traceback.format_exc(),'time':utc(),'pid':os.getpid(),'gpu':gpu()});raise
