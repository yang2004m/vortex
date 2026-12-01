from common import *
from train import verify_binding
import traceback
from transformers import StoppingCriteria,StoppingCriteriaList
class WallStop(StoppingCriteria):
 def __init__(self,seconds):self.t=time.perf_counter();self.seconds=seconds;self.hit=False
 def __call__(self,input_ids,scores,**kwargs):self.hit=time.perf_counter()-self.t>=self.seconds;return self.hit

def main():
 binding=verify_binding();lock=json.loads((ROOT/'results/finals.lock.json').read_text(encoding='utf-8'));assert lock['generation_calls_before_lock']==0 and lock['optimizer_updates']==180
 for f in lock['finals']:assert sha(f['path'])==f['file_sha256']
 status={'state':'evaluation_loading','pid':os.getpid(),'started_utc':utc(),'generation_calls_started':0,'generation_calls_completed':0,'optimizer_updates':0,'binding_sha256':binding,'final_lock_sha256':sha(ROOT/'results/finals.lock.json')};dump(ROOT/'results/eval_status.json',status)
 out=ROOT/'results/predictions';out.mkdir(exist_ok=True)
 assert not list(out.glob('*.json')),'Prediction files exist; no silent rerun'
 model,proc,info=load_model();warm_frozen(model,proc);assert frozen_sha(model)==lock['frozen_state_sha256']
 model.gradient_checkpointing_disable();model.eval()
 records=[]
 for fold in [0,1,2]:records.extend(json.loads((ROOT/('data/eval_fold_'+str(fold)+'.json')).read_text(encoding='utf-8'))['records'])
 records=sorted(records,key=lambda r:r['id']);assert len(records)==39 and all('boxes' not in r for r in records)
 alloutputs=[]
 def infer(arm,r,final=None):
  key=arm+'_'+r['id'];prepared=prepare_record(proc,r,False);inputs={k:v.cuda() for k,v in prepared['inputs'].items()}
  assert status['generation_calls_started']<P['eval']['generation_call_limit'];status['generation_calls_started']+=1;status.update(state='generating',arm=arm,current_id=r['id']);dump(ROOT/'results/eval_status.json',status)
  stop=WallStop(P['generation']['max_seconds_each']);torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();t=time.perf_counter()
  with torch.inference_mode():g=model.generate(**inputs,max_new_tokens=160,do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
  torch.cuda.synchronize();elapsed=time.perf_counter()-t;tokens=g[:,inputs['input_ids'].shape[1]:];raw=proc.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
  row={'id':r['id'],'filename':Path(r['path']).name,'arm':arm,'fold':r['fold'],'group_id':r['group_id'],'image_path':r['path'],'image_sha256':r['sha256'],'width':r['width'],'height':r['height'],'raw_output':raw,'generated_tokens':int(tokens.shape[1]),'seconds':elapsed,'wall_stop_hit':stop.hit,'token_cap_hit':int(tokens.shape[1])>=160,'input_sha256':prepared['input_sha256'],'grid':prepared['grid'],'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'final_file_sha256':None if final is None else final['file_sha256'],'final_adapter_sha256':None if final is None else final['adapter_state_sha256'],'binding_sha256':binding,'optimizer_updates':0}
  dump(out/(key+'.json'),row);alloutputs.append(row);status['generation_calls_completed']+=1;dump(ROOT/'results/eval_status.json',status)
  print(json.dumps({'event':'image_done','arm':arm,'id':r['id'],'generated_tokens':row['generated_tokens'],'seconds':elapsed,'calls':status['generation_calls_completed']}),flush=True)
  del inputs,g,tokens;torch.cuda.empty_cache()
 with model.disable_adapter():
  for r in records:infer('raw_qwen',r)
 for final in sorted(lock['finals'],key=lambda x:x['fold']):
  ck=torch.load(final['path'],map_location='cpu',weights_only=False);assert ck['fold']==final['fold'] and ck['step']==60 and ck['frozen_state_sha256']==lock['frozen_state_sha256'];load_trainable(model,ck['adapter']);assert state_sha(trainable(model))==final['adapter_state_sha256'];del ck
  for r in records:
   if r['fold']==final['fold']:infer('sft_qwen',r,final)
 assert len(alloutputs)==78 and status['generation_calls_completed']==78
 assert frozen_sha(model)==lock['frozen_state_sha256']
 for final in lock['finals']:assert sha(final['path'])==final['file_sha256']
 dump(ROOT/'results/raw_predictions.json',{'records':alloutputs,'scope':'39 raw + 39 true date-heldout SFT; no GT given to inference'})
 status.update(state='evaluation_complete_pending_local_audit',finished_utc=utc(),base_unchanged=True);dump(ROOT/'results/eval_status.json',status);print(json.dumps({'event':'evaluation_complete','calls':78}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  dump(ROOT/('results/eval_failure_'+str(int(time.time()))+'.json'),{'state':'evaluation_failed','error':repr(e),'traceback':traceback.format_exc(),'utc':utc(),'pid':os.getpid()});traceback.print_exc();sys.exit(1)
