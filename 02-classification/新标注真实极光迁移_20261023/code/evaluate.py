from runtime import *
from transformers import StoppingCriteria,StoppingCriteriaList
import traceback
class WallStop(StoppingCriteria):
 def __init__(self,seconds):self.start=time.perf_counter();self.limit=seconds;self.hit=False
 def __call__(self,input_ids,scores,**kwargs):self.hit=time.perf_counter()-self.start>=self.limit;return self.hit

def main():
 binding=verify_binding();lock=read(ROOT/'results/finals.lock.json');pre=read(ROOT/'review/preflight.json');assert lock['optimizer_updates']==120 and lock['generation_calls_before_lock']==0 and lock['binding_sha256']==binding
 out=ROOT/'results/predictions';out.mkdir(exist_ok=True);assert not list(out.glob('*.json')),'No duplicate generation'
 refs={r['id']:r for r in read(ROOT/'data/cpu_input_manifest.json')['records'] if r['kind'].startswith('GT_free_')}
 status={'state':'evaluation_loading','pid':os.getpid(),'started_utc':utc(),'generation_calls_started':0,'generation_calls_completed':0,'optimizer_updates':0,'binding_sha256':binding,'final_lock_sha256':sha(ROOT/'results/finals.lock.json')};dump(ROOT/'results/eval_status.json',status)
 model,proc,info=load_model();warm_frozen(model,proc);assert frozen_value_sha(model)==lock['frozen_state_sha256'];model.gradient_checkpointing_disable();model.eval()
 variants=[{'arm':'frozen_source_fold0',**P['source_adapter']}]+[{'arm':f['arm'],**f} for f in lock['finals']];outputs=[];checks=[]
 for split in ['dev','test']:
  if split=='test':
   assert len(outputs)==27 and all(r['split']=='dev' for r in outputs);assert verify_binding()==binding
   dump(ROOT/'results/test_release.json',{'state':'test_once_released','locked_final_sha256':sha(ROOT/'results/finals.lock.json'),'all27_dev_raw_outputs_persisted':True,'no_dev_weight_or_config_selection':True,'binding_sha256':binding,'time':utc()})
  records=read(ROOT/('data/infer_'+split+'.json'))['records'];assert all('boxes' not in r for r in records)
  for final in variants:
   assert sha(final['path'])==final['file_sha256'];ck=torch.load(final['path'],map_location='cpu',weights_only=False);load_trainable(model,ck['adapter']);assert state_sha(trainable(model))==final['adapter_state_sha256'];del ck
   for r in sorted(records,key=lambda r:r['id']):
    e=prepare_record(proc,r,False);assert e['input_sha256']==refs[r['id']]['input_sha256'];inp={k:v.cuda() for k,v in e['inputs'].items()};status['generation_calls_started']+=1;assert status['generation_calls_started']<=60;status.update(state='generating',split=split,arm=final['arm'],current_id=r['id']);dump(ROOT/'results/eval_status.json',status);torch.cuda.empty_cache();stop=WallStop(90);torch.cuda.synchronize();t=time.perf_counter()
    with torch.inference_mode():g=model.generate(**inp,max_new_tokens=160,do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
    torch.cuda.synchronize();tokens=g[:,inp['input_ids'].shape[1]:];raw=proc.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
    row={'id':r['id'],'filename':Path(r['path']).name,'arm':final['arm'],'split':split,'group_id':r['group_id'],'image_sha256':r['sha256'],'width':r['width'],'height':r['height'],'raw_output':raw,'generated_tokens':int(tokens.shape[1]),'seconds':time.perf_counter()-t,'input_sha256':e['input_sha256'],'grid':e['grid'],'wall_stop_hit':stop.hit,'token_cap_hit':int(tokens.shape[1])>=160,'final_file_sha256':final['file_sha256'],'final_adapter_sha256':final['adapter_state_sha256'],'binding_sha256':binding};dump(out/(split+'_'+final['arm']+'_'+r['id']+'.json'),row);outputs.append(row);status['generation_calls_completed']+=1;dump(ROOT/'results/eval_status.json',status);print(json.dumps({'event':'image_done','split':split,'arm':final['arm'],'calls':len(outputs),'tokens':row['generated_tokens']}),flush=True);del inp,g,tokens;torch.cuda.empty_cache()
   check={'split':split,'arm':final['arm'],'adapter_state_sha256':state_sha(trainable(model)),'raw_frozen_state_sha256':frozen_sha(model),'canonical_exact_frozen_state_sha256':frozen_value_sha(model)};dump(ROOT/('results/state_'+split+'_'+final['arm']+'.json'),check);assert check['adapter_state_sha256']==final['adapter_state_sha256'] and check['raw_frozen_state_sha256']==pre['raw_frozen_infer_sha256'] and check['canonical_exact_frozen_state_sha256']==lock['frozen_state_sha256'];checks.append(check)
 assert len(outputs)==60 and status['generation_calls_started']==status['generation_calls_completed']==60;dump(ROOT/'results/raw_predictions.json',{'records':outputs});status.update(state='evaluation_complete_pending_local_numeric_audit',finished_utc=utc(),terminal_checks=checks);dump(ROOT/'results/eval_status.json',status)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/eval_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'time':utc()});raise
