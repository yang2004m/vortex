from common import *
from train import verify_binding
import traceback

def main():
 binding=verify_binding();lock=json.loads((ROOT/'results/finals.lock.json').read_text(encoding='utf-8'));assert lock['optimizer_updates']==180 and lock['generation_calls_before_lock']==0
 ref=json.loads((ROOT/'data/reference_models.json').read_text(encoding='utf-8'));assert sha(ref['source_final_lock_path'])==ref['source_final_lock_sha256'];old=json.loads(Path(ref['source_final_lock_path']).read_text(encoding='utf-8'))
 records=json.loads((ROOT/'data/legacy39.json').read_text(encoding='utf-8'))['records'];inputs={r['id']:r for r in json.loads((ROOT/'data/original_input_manifest.json').read_text(encoding='utf-8'))['records']}
 status={'state':'mechanism_loading','pid':os.getpid(),'teacher_forced_forwards_started':0,'teacher_forced_forwards_completed':0,'optimizer_updates':0,'generation_calls':0,'uses_GT_only_for_offline_diagnostic_not_for_F1_inference':True};dump(ROOT/'results/mechanism_status.json',status)
 model,proc,info=load_model();warm_frozen(model,proc);assert frozen_value_sha(model)==lock['frozen_state_sha256'];model.gradient_checkpointing_disable();model.eval();output=[]
 for arm,finals in [('uniform_sft60_reused',old['finals']),('boundary_only',lock['finals'])]:
  for final in sorted(finals,key=lambda x:x['fold']):
   assert sha(final['path'])==final['file_sha256'];ck=torch.load(final['path'],map_location='cpu',weights_only=False);load_trainable(model,ck['adapter']);assert state_sha(trainable(model))==final['adapter_state_sha256'];del ck
   for r in sorted([v for v in records if v['fold']==final['fold']],key=lambda v:v['id']):
    assert status['teacher_forced_forwards_started']<78;status['teacher_forced_forwards_started']+=1;dump(ROOT/'results/mechanism_status.json',status);e=prepare_record(proc,r,True);assert e['input_sha256']==inputs[r['id']]['input_sha256'] and e['boundary_events']==inputs[r['id']]['boundary_events'];inp={k:v.cuda() for k,v in e['inputs'].items()};n=e['answer_len']
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):out=model(**inp,use_cache=False,logits_to_keep=n+1,return_dict=True)
    ce=torch.nn.functional.cross_entropy(out.logits[:,:-1,:].float().reshape(-1,out.logits.shape[-1]),inp['input_ids'][:,-n:].reshape(-1),reduction='none').cpu();events=[{**v,'nll':float(ce[v['index']])} for v in e['boundary_events']];assert all(math.isfinite(v['nll']) for v in events)
    output.append({'arm':arm,'id':r['id'],'fold':r['fold'],'input_sha256':e['input_sha256'],'gt_count':len(r['boxes']),'final_file_sha256':final['file_sha256'],'mean_answer_token_ce':float(ce.mean()),'boundary_events':events});status['teacher_forced_forwards_completed']+=1;del out,inp,ce;torch.cuda.empty_cache()
   raw=frozen_sha(model);value=frozen_value_sha(model);dump(ROOT/('results/mechanism_'+arm+'_fold_'+str(final['fold'])+'_state.json'),{'raw_frozen_sha256':raw,'canonical_exact_frozen_sha256':value});assert value==lock['frozen_state_sha256']
 assert len(output)==78 and status['teacher_forced_forwards_completed']==78
 dump(ROOT/'results/teacher_forced_boundary_diagnostic.json',{'records':output,'not_inference_predictions':True,'no_weight_or_prompt_selection':True});status.update(state='mechanism_complete',optimizer_updates=0,generation_calls=0,frozen_values_unchanged=True);dump(ROOT/'results/mechanism_status.json',status);print(json.dumps({'event':'mechanism_complete','teacher_forced_forwards':78,'new_generations':0,'updates':0}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/mechanism_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc()});raise
