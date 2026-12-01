from common import *
from train import verify_binding
from transformers import StoppingCriteria,StoppingCriteriaList
import traceback
class WallStop(StoppingCriteria):
 def __init__(self,seconds):self.start=time.perf_counter();self.limit=seconds;self.hit=False
 def __call__(self,input_ids,scores,**kwargs):self.hit=time.perf_counter()-self.start>=self.limit;return self.hit

def main():
 binding=verify_binding();lock=json.loads((ROOT/'results/finals.lock.json').read_text(encoding='utf-8'));pre=json.loads((ROOT/'review/preflight.json').read_text(encoding='utf-8'));assert lock['generation_calls_before_lock']==0 and lock['optimizer_updates']==180
 for f in lock['finals']:assert sha(f['path'])==f['file_sha256']
 status={'state':'evaluation_loading','pid':os.getpid(),'started_utc':utc(),'generation_calls_started':0,'generation_calls_completed':0,'optimizer_updates':0,'binding_sha256':binding,'final_lock_sha256':sha(ROOT/'results/finals.lock.json')};dump(ROOT/'results/eval_status.json',status)
 out=ROOT/'results/predictions';out.mkdir(exist_ok=True);assert not list(out.glob('*.json'))
 model,proc,info=load_model();warm_frozen(model,proc);assert frozen_value_sha(model)==lock['frozen_state_sha256'];model.gradient_checkpointing_disable();model.eval()
 records=[]
 for f in range(3):records.extend(json.loads((ROOT/('data/eval_fold_'+str(f)+'.json')).read_text(encoding='utf-8'))['records'])
 assert len(records)==39 and all('boxes' not in r for r in records)
 reference={r['id']:r for r in json.loads((ROOT/'data/reference_input_signatures.json').read_text(encoding='utf-8'))['records']}
 outputs=[];fold_checks=[]
 for final in sorted(lock['finals'],key=lambda f:f['fold']):
  ck=torch.load(final['path'],map_location='cpu',weights_only=False);assert ck['step']==60 and ck['fold']==final['fold'];load_trainable(model,ck['adapter']);assert state_sha(trainable(model))==final['adapter_state_sha256'];del ck
  for r in sorted([r for r in records if r['fold']==final['fold']],key=lambda r:r['id']):
   e=prepare_record(proc,r,False);assert e['input_sha256']==reference[r['id']]['input_sha256'];inp={k:v.cuda() for k,v in e['inputs'].items()}
   assert status['generation_calls_started']<39;status['generation_calls_started']+=1;status.update(state='generating',fold=r['fold'],current_id=r['id']);dump(ROOT/'results/eval_status.json',status)
   torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats();stop=WallStop(90);torch.cuda.synchronize();t=time.perf_counter()
   with torch.inference_mode():g=model.generate(**inp,max_new_tokens=160,do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
   torch.cuda.synchronize();tokens=g[:,inp['input_ids'].shape[1]:];raw=proc.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
   row={'id':r['id'],'filename':Path(r['path']).name,'arm':'vision_merger_sft60','fold':r['fold'],'group_id':r['group_id'],'image_sha256':r['sha256'],'width':r['width'],'height':r['height'],'raw_output':raw,'generated_tokens':int(tokens.shape[1]),'seconds':time.perf_counter()-t,'input_sha256':e['input_sha256'],'grid':e['grid'],'wall_stop_hit':stop.hit,'token_cap_hit':int(tokens.shape[1])>=160,'final_file_sha256':final['file_sha256'],'final_adapter_sha256':final['adapter_state_sha256'],'peak_allocated_MiB':torch.cuda.max_memory_allocated()/2**20,'peak_reserved_MiB':torch.cuda.max_memory_reserved()/2**20,'binding_sha256':binding}
   dump(out/(r['id']+'.json'),row);outputs.append(row);status['generation_calls_completed']+=1;dump(ROOT/'results/eval_status.json',status)
   print(json.dumps({'event':'image_done','id':r['id'],'fold':r['fold'],'calls':status['generation_calls_completed'],'tokens':row['generated_tokens'],'seconds':row['seconds']}),flush=True);del inp,g,tokens;torch.cuda.empty_cache()
  # Persist exact terminal signatures BEFORE assertions; raw dtype changes and numerical values are distinct.
  raw_base=frozen_sha(model);value_base=frozen_value_sha(model);check={'fold':final['fold'],'raw_frozen_state_sha256':raw_base,'canonical_exact_frozen_value_sha256':value_base,'expected_raw_infer_sha256':pre['raw_frozen_infer_sha256'],'expected_frozen_value_sha256':lock['frozen_state_sha256']};dump(ROOT/('results/eval_fold_'+str(final['fold'])+'_state.json'),check)
  assert raw_base==pre['raw_frozen_infer_sha256'] and value_base==lock['frozen_state_sha256'];fold_checks.append(check)
 assert len(outputs)==39 and status['generation_calls_started']==status['generation_calls_completed']==39
 dump(ROOT/'results/raw_predictions.json',{'records':outputs,'old_controls_reused_not_rerun':True})
 status.update(state='evaluation_complete_pending_local_audit',base_exact_values_unchanged=True,fold_terminal_checks=fold_checks,finished_utc=utc());dump(ROOT/'results/eval_status.json',status)
if __name__=='__main__':
 try:main()
 except Exception as e:
  dump(ROOT/('results/eval_failure_'+str(int(time.time()))+'.json'),{'state':'evaluation_failed','error':repr(e),'traceback':traceback.format_exc(),'time':utc()});raise
