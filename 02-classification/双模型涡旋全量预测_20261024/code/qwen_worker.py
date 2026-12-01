from job_io import *
from common import load_model,trainable,state_sha,warm_frozen,frozen_value_sha,frozen_sha,load_trainable,prepare_record
import torch,traceback
from transformers import StoppingCriteria,StoppingCriteriaList
from metrics import parse
class WallStop(StoppingCriteria):
 def __init__(self):self.start=time.perf_counter();self.hit=False
 def __call__(self,input_ids,scores,**kw):self.hit=time.perf_counter()-self.start>=90;return self.hit

def main():
 binding=verify_binding();rr=cases();cached={r['image_sha256']:r for r in read(ROOT/'data/qwen_cache_candidates.json')['records']};done=sum(completed('qwen',c,binding) for c in rr);calls=0;reused=0;start=time.perf_counter();budget();status('qwen','loading',completed=done);model,proc,info=load_model();assert state_sha(trainable(model))=='8f1ec5bfed703d6ee4f3130701fd2b196f92b743939120b0e6cdc76f56ff064d';warm_frozen(model,proc);base=frozen_value_sha(model);assert base=='55656bbb52422c6c62e38a46de278b122a03c60aac39efde97ccfdd515867cea';model.gradient_checkpointing_disable();model.eval();dump(ROOT/'review/qwen_loading.json',dict(state='PASS',base_numeric_sha256=base,info=info,optimizer_updates=0,time=utc()))
 # A fixed historical cached case is deliberately generated again, as this job's runtime regression.
 pilot=read(ROOT/'data/qwen_cache_candidates.json')['pilot_id'];regression_done=(ROOT/'review/qwen_regression.json').exists()
 for fold in range(3):
  src=next(f for f in P['qwen']['source_finals'] if f['fold']==fold);assert sha(src['path'])==src['file_sha256'];ck=torch.load(src['path'],map_location='cpu',weights_only=False);load_trainable(model,ck['adapter']);assert state_sha(trainable(model))==src['adapter_state_sha256'];del ck
  group=sorted([c for c in rr if c['source_fold']==fold],key=lambda c:(c['id']!=pilot,c['sha256'] not in cached,c['id']))
  for c in group:
   if completed('qwen',c,binding):continue
   assert time.perf_counter()-start<12*3600;status('qwen','preparing',completed=done,generation_calls=calls,reused=reused,current_filename=c['filename'],source_fold=fold,elapsed_seconds=time.perf_counter()-start)
   e=prepare_record(proc,c,False);ref=cached.get(c['sha256']);can_cache=bool(ref and ref['source_fold']==fold and ref['source_file_sha256']==src['file_sha256'] and ref['source_adapter_sha256']==src['adapter_state_sha256'] and ref['input_sha256']==e['input_sha256']);extra={}
   if can_cache and c['id']!=pilot:
    raw=ref['raw_output'];provenance='verified_previous_inference';reused+=1;extra=dict(cached_source=ref['cache_source'],cached_original_row_sha256=ref['original_row_sha256'],generated_tokens=ref['generated_tokens'],seconds=0.,original_generation_seconds=ref.get('seconds'),wall_stop_hit=ref.get('wall_stop_hit',False),token_cap_hit=ref.get('token_cap_hit',False))
   else:
    tokenid=c['id']+'_'+str(os.getpid());attemptfile=ROOT/'results/attempts'/(tokenid+'.json');dump(attemptfile,dict(state='started',time=utc(),image_id=c['id'],source_fold=fold,checkpoint_sha256=src['file_sha256'],input_sha256=e['input_sha256']));calls+=1;status('qwen','generating',completed=done,generation_calls=calls,reused=reused,current_filename=c['filename'],source_fold=fold,elapsed_seconds=time.perf_counter()-start);inp={k:v.cuda() for k,v in e['inputs'].items()};stop=WallStop();torch.cuda.synchronize();t=time.perf_counter()
    with torch.inference_mode():g=model.generate(**inp,max_new_tokens=160,do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
    torch.cuda.synchronize();tokens=g[:,inp['input_ids'].shape[1]:];raw=proc.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0];provenance='new_inference';extra=dict(generated_tokens=int(tokens.shape[1]),seconds=time.perf_counter()-t,wall_stop_hit=stop.hit,token_cap_hit=int(tokens.shape[1])>=160,attempt_id=tokenid)
    # Preserve the actual raw response before parsing, regression assertions, or rendering.
    dump(ROOT/'results/raw_responses'/(tokenid+'.json'),dict(id=c['id'],image_sha256=c['sha256'],raw_output=raw,input_sha256=e['input_sha256'],source_fold=fold,checkpoint_sha256=src['file_sha256'],**extra))
    if c['id']==pilot:
     assert can_cache,'Pilot original input/checkpoint contract mismatch';dump(ROOT/'review/qwen_regression.json',dict(state='PASS' if raw==ref['raw_output'] else 'FAIL',id=c['id'],input_sha256=e['input_sha256'],original=ref['raw_output'],actual=raw,source=ref['cache_source'],actual_new_generation=True,optimizer_updates=0,time=utc()));assert raw==ref['raw_output'],'Ordinary Qwen runtime regression changed';regression_done=True
    del inp,g,tokens;torch.cuda.empty_cache()
   assert regression_done,'Runtime regression must finish before bulk predictions';parsed=parse(raw,c['width'],c['height'],repair=False);boxes=[dict(zip(['x1','y1','x2','y2'],b),score=None) for b in parsed['boxes']];result_status='invalid_output' if not parsed['json_ok'] or not parsed['schema_ok'] else ('ok' if boxes else 'no_box')
   row=commit(c,'qwen',binding,boxes,src,result_status=result_status,provenance=provenance,input_sha256=e['input_sha256'],grid=e['grid'],raw_output=raw,parse=parsed,source_adapter_sha256=src['adapter_state_sha256'],**extra);done+=1
   if provenance=='new_inference':dump(attemptfile,dict(state='committed',time=utc(),image_id=c['id'],prediction_sha256=sha(pred_path('qwen',c)),**extra))
   status('qwen','predicting',completed=done,generation_calls=calls,reused=reused,current_filename=c['filename'],source_fold=fold,elapsed_seconds=time.perf_counter()-start)
   if done%25==0:refresh(exports=done%100==0);budget();print(json.dumps({'model':'qwen','completed':done,'total':len(rr),'calls':calls,'reused':reused}),flush=True)
  check=dict(source_fold=fold,adapter_sha256=state_sha(trainable(model)),canonical_base_sha256=frozen_value_sha(model),raw_base_sha256=frozen_sha(model),any_grad_present=any(p.grad is not None for p in model.parameters()));dump(ROOT/('review/qwen_terminal_fold'+str(fold)+'.json'),check);assert check['adapter_sha256']==src['adapter_state_sha256'] and check['canonical_base_sha256']==check['raw_base_sha256']==base and not check['any_grad_present']
 refresh(exports=True);status('qwen','complete',completed=done,generation_calls=calls,reused=reused,elapsed_seconds=time.perf_counter()-start);assert done==len(rr)
if __name__=='__main__':
 try:main()
 except BaseException as e:dump(ROOT/('results/qwen_failure_'+str(os.getpid())+'.json'),dict(time=utc(),error=repr(e),traceback=traceback.format_exc()));status('qwen','failed',error=repr(e));raise
