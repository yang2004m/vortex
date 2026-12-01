from common import *
import traceback,shutil

def verify_binding():
 b=json.loads((ROOT/'binding.json').read_text(encoding='utf-8'))
 for e in b['files']:assert sha(ROOT/e['path'])==e['sha256'],e['path']
 return sha(ROOT/'binding.json')

def main():
 binding=verify_binding();pre=json.loads((ROOT/'review/preflight.json').read_text(encoding='utf-8'));assert pre['state']=='preflight_pass'
 assert not (ROOT/'results/finals.lock.json').exists(),'Already trained; no duplicate launch'
 status={'state':'training_loading','started_utc':utc(),'pid':os.getpid(),'binding_sha256':binding,'optimizer_updates_started':0,'optimizer_updates_completed':0,'generation_calls':0,'treatment':'main_visual_merger_lora_uniform_loss','gpu_before':gpu()};dump(ROOT/'results/train_status.json',status)
 start=time.perf_counter();model,proc,info=load_model();warm_frozen(model,proc)
 initial=trainable(model);initial_sha=state_sha(initial);base_sha=frozen_value_sha(model)
 assert initial_sha==pre['initial_adapter_sha256'];assert info['language_initial_sha256']==P['reference_initial_adapter_sha256'];assert base_sha==pre['frozen_state_sha256']
 dump(ROOT/'results/initialization.json',{'initial_adapter_sha256':initial_sha,'frozen_state_sha256':base_sha,'model_info':info,'protocol_sha256':sha(ROOT/'protocol.json')})
 finals=[]
 ledger=ROOT/'results/optimizer_journal.jsonl'
 def journal(x):
  with ledger.open('a',encoding='utf-8') as f:f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
 for fold in P['training']['folds']:
  out=ROOT/('results/fold_'+str(fold));out.mkdir(exist_ok=True)
  records=json.loads((ROOT/('data/train_fold_'+str(fold)+'.json')).read_text(encoding='utf-8'))['records']
  evalr=json.loads((ROOT/('data/eval_fold_'+str(fold)+'.json')).read_text(encoding='utf-8'))['records'];assert set(r['group_id'] for r in records).isdisjoint(r['group_id'] for r in evalr)
  assert all(r['fold']!=fold for r in records)
  load_trainable(model,initial);seed_all(P['training']['seed']);assert state_sha(trainable(model))==initial_sha
  opt=optimizer(model);scale=scaler();order=plans(fold,records)
  static_plan=json.loads((ROOT/('data/plan_fold_'+str(fold)+'.json')).read_text(encoding='utf-8'));assert order==static_plan['ids_by_update'];order_sha=sha(ROOT/('data/plan_fold_'+str(fold)+'.json'))
  mean_count=sum(len(r['boxes']) for r in records)/len(records);assert mean_count==P['treatment']['expected_means'][str(fold)]
  cache={r['id']:prepare_record(proc,r,True) for r in records}
  for r in records:cache[r['id']]['weight']=1.0
  byid={r['id']:r for r in records}
  dump(out/'input_manifest.json',{'records':[{'id':r['id'],'group_id':r['group_id'],'image_sha256':r['sha256'],'input_sha256':cache[r['id']]['input_sha256'],'target':cache[r['id']]['target'],'gt_count':len(r['boxes']),'loss_weight':cache[r['id']]['weight'],'mean_train_gt_count':mean_count,'answer_tokens':cache[r['id']]['answer_len'],'image_grid_thw':cache[r['id']]['grid']} for r in records]})
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();history=[]
  for step,ids in enumerate(order,1):
   if time.perf_counter()-start>P['budget']['formal_wall_seconds_max']:raise TimeoutError('Formal training wall limit reached')
   assert status['optimizer_updates_started']<P['budget']['formal_optimizer_updates_max']
   status.update(state='training',fold=fold,step_started=step);status['optimizer_updates_started']+=1;dump(ROOT/'results/train_status.json',status)
   journal({'event':'started','fold':fold,'step':step,'ids':ids,'groups':[byid[i]['group_id'] for i in ids],'input_sha256':[cache[i]['input_sha256'] for i in ids],'loss_weights':[cache[i]['weight'] for i in ids],'time':utc()})
   torch.cuda.synchronize();t=time.perf_counter();row=update(model,opt,scale,[cache[i] for i in ids]);torch.cuda.synchronize()
   row.update(fold=fold,step=step,ids=ids,seconds=time.perf_counter()-t,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
   history.append(row);status['optimizer_updates_completed']+=1;journal({'event':'completed',**row,'time':utc()})
   status.update(step_completed=step,last_loss=row['loss'],peak_reserved_MiB=row['peak_reserved_MiB'],elapsed_seconds=time.perf_counter()-start);dump(ROOT/'results/train_status.json',status);dump(out/'run_status.json',status)
   if step in P['training']['checkpoints']:
    receipt=save_checkpoint(out/('step_'+str(step)+'.pt'),model,opt,scale,fold,step,base_sha,initial_sha,order_sha)
    dump(out/('step_'+str(step)+'_receipt.json'),receipt)
   if step%10==0:print(json.dumps({'event':'training_progress','fold':fold,'step':step,'loss':row['loss'],'updates_completed':status['optimizer_updates_completed'],'seconds':row['seconds']}),flush=True)
  assert frozen_value_sha(model)==base_sha,'Frozen base changed during real training'
  final=out/'final.pt';shutil.copyfile(out/'step_60.pt',final);receipt.update(path=str(final),file_sha256=sha(final));finals.append(receipt)
  dump(out/'training_history.json',history);dump(out/'run_status.json',{'state':'complete','fold':fold,'updates':60,'heldout_groups':sorted(set(r['group_id'] for r in evalr)),'train_ids':[r['id'] for r in records],'base_unchanged':True,'frozen_state_sha256':base_sha,'initial_adapter_sha256':initial_sha,'final':receipt,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20})
  del opt,scale,cache;model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
 assert status['optimizer_updates_completed']==180 and status['optimizer_updates_started']==180
 lock={'state':'all_three_final60_locked','finals':finals,'initial_adapter_sha256':initial_sha,'frozen_state_sha256':base_sha,'binding_sha256':binding,'optimizer_updates':180,'locked_utc':utc(),'generation_calls_before_lock':0}
 dump(ROOT/'results/finals.lock.json',lock);status.update(state='training_complete',finished_utc=utc(),final_lock_sha256=sha(ROOT/'results/finals.lock.json'),elapsed_seconds=time.perf_counter()-start);dump(ROOT/'results/train_status.json',status);print(json.dumps({'event':'training_complete','updates':180,'seconds':status['elapsed_seconds']}),flush=True)

if __name__=='__main__':
 try:main()
 except Exception as e:
  failure={'state':'training_failed','error':repr(e),'traceback':traceback.format_exc(),'time':utc(),'pid':os.getpid(),'gpu':gpu()};dump(ROOT/('results/train_failure_'+str(int(time.time()))+'.json'),failure);traceback.print_exc();sys.exit(1)
