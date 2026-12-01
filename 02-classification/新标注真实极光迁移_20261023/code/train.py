from runtime import *
import traceback,shutil

def main():
 binding=verify_binding();pre=read(ROOT/'review/preflight.json');assert pre['state']=='preflight_pass';assert not (ROOT/'results/finals.lock.json').exists();assert not (ROOT/'results/optimizer_journal.jsonl').exists(),'No duplicate or unbudgeted replay'
 status={'state':'training_loading','started_utc':utc(),'pid':os.getpid(),'binding_sha256':binding,'optimizer_updates_started':0,'optimizer_updates_completed':0,'generation_calls':0,'gpu_before':gpu()};dump(ROOT/'results/train_status.json',status)
 start=time.perf_counter();model,proc,info=load_model();warm_frozen(model,proc);initial=source_state();load_trainable(model,initial);initial_sha=state_sha(initial);base_sha=frozen_value_sha(model);assert initial_sha==pre['initial_adapter_sha256'] and base_sha==pre['frozen_state_sha256'];dump(ROOT/'results/initialization.json',{'source_sha256':P['source_adapter']['file_sha256'],'initial_adapter_sha256':initial_sha,'frozen_state_sha256':base_sha,'model_info':info})
 allr=all_train();byid={r['id']:r for r in allr};held={r['group_id'] for s in ['dev','test'] for r in read(ROOT/('data/infer_'+s+'.json'))['records']};assert set(r['group_id'] for r in allr).isdisjoint(held)
 cache={r['id']:prepare_record(proc,r,True) for r in allr};refs={r['id']:r for r in read(ROOT/'data/cpu_input_manifest.json')['records'] if r['kind']=='supervised_train'}
 for i,e in cache.items():assert e['input_sha256']==refs[i]['input_sha256'] and e['target']==refs[i]['target']
 finals=[];ledger=ROOT/'results/optimizer_journal.jsonl'
 for ai,arm in enumerate(P['arms']):
  out=ROOT/'results'/arm;out.mkdir(exist_ok=True);load_trainable(model,initial);seed_all(26);opt=optimizer(model);sc=scaler();order=read(ROOT/('data/plan_'+arm+'.json'))['ids_by_update'];assert len(order)==60;order_sha=sha(ROOT/('data/plan_'+arm+'.json'));history=[]
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
  for step,ids in enumerate(order,1):
   assert len(ids)==4 and status['optimizer_updates_started']<120 and shutil.disk_usage(ROOT).free/2**30>=20
   if time.perf_counter()-start>P['budget']['formal_wall_seconds_max']:raise TimeoutError('fixed training wall budget')
   status.update(state='training',arm=arm,step_started=step);status['optimizer_updates_started']+=1;dump(ROOT/'results/train_status.json',status)
   journal(ledger,{'event':'started','arm':arm,'step':step,'ids':ids,'groups':[byid[i]['group_id'] for i in ids],'input_sha256':[cache[i]['input_sha256'] for i in ids],'gt_counts':[len(byid[i]['boxes']) for i in ids],'time':utc()})
   torch.cuda.synchronize();t=time.perf_counter();row=update(model,opt,sc,[cache[i] for i in ids]);torch.cuda.synchronize();row.update(arm=arm,step=step,ids=ids,seconds=time.perf_counter()-t,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20);history.append(row);status['optimizer_updates_completed']+=1;journal(ledger,{'event':'completed',**row,'time':utc()});status.update(step_completed=step,last_loss=row['loss'],elapsed_seconds=time.perf_counter()-start);dump(ROOT/'results/train_status.json',status);dump(out/'run_status.json',status)
   if step in [20,40,60]:receipt=save_checkpoint(out/('step_'+str(step)+'.pt'),model,opt,sc,ai,step,base_sha,initial_sha,order_sha);receipt['arm']=arm;dump(out/('step_'+str(step)+'_receipt.json'),receipt)
   if step%10==0:print(json.dumps({'event':'training_progress','arm':arm,'step':step,'loss':row['loss'],'actual_updates':status['optimizer_updates_completed']}),flush=True)
  assert frozen_value_sha(model)==base_sha
  final=out/'final.pt';shutil.copyfile(out/'step_60.pt',final);receipt.update(path=str(final),file_sha256=sha(final));finals.append(receipt);dump(out/'training_history.json',history);dump(out/'run_status.json',{'state':'complete','arm':arm,'updates':60,'source_adapter_sha256':initial_sha,'final':receipt,'frozen_base_unchanged':True});del opt,sc;model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
 assert status['optimizer_updates_started']==status['optimizer_updates_completed']==120
 lock={'state':'both_final60_locked_before_eval','finals':finals,'frozen_source':P['source_adapter'],'initial_adapter_sha256':initial_sha,'frozen_state_sha256':base_sha,'binding_sha256':binding,'optimizer_updates':120,'generation_calls_before_lock':0,'locked_utc':utc()};dump(ROOT/'results/finals.lock.json',lock);status.update(state='training_complete',finished_utc=utc(),elapsed_seconds=time.perf_counter()-start,final_lock_sha256=sha(ROOT/'results/finals.lock.json'));dump(ROOT/'results/train_status.json',status);print(json.dumps({'event':'training_complete','actual_updates':120}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/train_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'pid':os.getpid(),'time':utc()});raise
