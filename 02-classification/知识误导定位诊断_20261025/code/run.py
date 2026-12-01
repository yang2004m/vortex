from common import *
import traceback, shutil
from transformers import StoppingCriteria, StoppingCriteriaList
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write_new(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f: json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
def verify_new_binding():
 b=read(ROOT/'binding.json')
 for e in b['files']:
  q=Path(e['path']);assert q.stat().st_size==e['bytes'] and sha(q)==e['sha256'],str(q)
 return sha(ROOT/'binding.json')
def main():
 started=time.perf_counter();assert not (ROOT/'results/generation_journal.jsonl').exists(),'No implicit generation resume'
 binding=verify_new_binding();pre=read(ROOT/'review/cpu_preflight.json');assert pre['state']=='PASS'
 cp=P['checkpoint'];assert sha(cp['path'])==cp['file_sha256'];ledger=ROOT/'results/generation_journal.jsonl'
 evalr=read(ROOT/'data/eval_inputs.json')['records'];refs=read(ROOT/'data/input_manifest.json')['records'];ref={(x['condition'],x['id']):x for x in refs}
 cache=read(ROOT/'data/baseline_cache_manifest.json')['records'];cache={x['id']:x for x in cache};pilot=P['regression_id']
 assert all('boxes' not in r for r in evalr)
 def limits():
  assert time.perf_counter()-started<P['budget']['wall_seconds_max'],'4 hour bound'
  assert shutil.disk_usage(ROOT).free>=20*2**30,'D free space floor'
  assert sum(q.stat().st_size for folder in ('results','logs') for q in (ROOT/folder).rglob('*') if q.is_file())<=2**30,'1GiB new output bound'
 select_arm('K_correct');model,proc,info=load_model();warm_frozen(model,proc)
 expected=read(ROOT/'data/source_preflight.json');base=frozen_value_sha(model)
 assert base==expected['frozen_numeric_sha256'],'Base numeric state mismatch'
 ck=torch.load(cp['path'],map_location='cpu',weights_only=False)
 assert ck['step']==1200 and ck['fold']==0 and len(ck['adapter'])==144
 assert state_sha(ck['adapter'])==cp['adapter_state_sha256']
 load_trainable(model,ck['adapter']);adapter_before=state_sha(ck['adapter']);del ck
 model.gradient_checkpointing_disable();model.eval();model.zero_grad(set_to_none=True);model.requires_grad_(False)
 assert not any(p.requires_grad or p.grad is not None for p in model.parameters())
 def adapter_digest():return state_sha({n:p for n,p in model.named_parameters() if '.lora_' in n})
 assert adapter_digest()==adapter_before
 write_new(ROOT/'results/initialization.json',{'state':'PASS','time':utc(),'pid':os.getpid(),'base_numeric_sha256':base,'adapter_sha256':adapter_before,'adapter_keys':144,'requires_grad_count':0,'optimizer_updates':0,'model_info':info,'binding_sha256':binding})
 class WallStop(StoppingCriteria):
  def __init__(self):self.t=time.perf_counter();self.hit=False
  def __call__(self,input_ids,scores,**kw):self.hit=time.perf_counter()-self.t>=90;return self.hit
 new_count=0;reuse_count=0
 def infer(condition,r,regression=False):
  nonlocal new_count
  limits();select_arm(condition);e=prepare_record(proc,r,False)
  assert e['input_sha256']==ref[(condition,r['id'])]['input_sha256']
  assert new_count<P['budget']['new_generation_max'];new_count+=1
  append_ledger(ledger,{'event':'started','condition':condition,'id':r['id'],'call_number':new_count,'input_sha256':e['input_sha256'],'time':utc(),'regression':regression})
  inp={k:v.cuda() for k,v in e['inputs'].items()};stop=WallStop();torch.cuda.synchronize();t=time.perf_counter()
  with torch.inference_mode():g=model.generate(**inp,max_new_tokens=160,do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
  torch.cuda.synchronize();tok=g[:,inp['input_ids'].shape[1]:];raw=proc.batch_decode(tok,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
  row={'id':r['id'],'filename':r['filename'],'condition':condition,'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'prompt_sha256':ref[(condition,r['id'])]['prompt_sha256'],'raw_output':raw,'generated_tokens':int(tok.shape[1]),'generated_token_ids':tok[0].cpu().tolist(),'token_cap_hit':tok.shape[1]>=160,'wall_stop_hit':stop.hit,'seconds':time.perf_counter()-t,'checkpoint_file_sha256':cp['file_sha256'],'adapter_sha256':adapter_before,'binding_sha256':binding,'optimizer_updates_during_generation':0,'provenance':'new_generation','call_number':new_count,'regression':regression}
  out=ROOT/'results/predictions'/condition/(r['id']+'.json')
  write_new(ROOT/'results/attempts'/(str(new_count).zfill(4)+'.json'),row)
  if regression:
   old=read(cache[r['id']]['path']);assert raw==old['raw_output'] and row['generated_tokens']==old['generated_tokens'],'Baseline regression mismatch; preserve started call and do not score'
   write_new(ROOT/'review/baseline_regression.json',{'state':'PASS','id':r['id'],'raw_output_exact':True,'generated_tokens_exact':True,'source_output_sha256':cache[r['id']]['file_sha256'],'actual_new_generations':1,'time':utc()})
  write_new(out,row);append_ledger(ledger,{'event':'completed','condition':condition,'id':r['id'],'output_sha256':sha(out),'call_number':new_count,'time':utc()})
  if new_count%8==0:print(json.dumps({'event':'progress','new_generations_completed':new_count,'reused':reuse_count,'total_expected':368}),flush=True)
  del inp,e,g,tok;torch.cuda.empty_cache()
 infer('P0_basic',next(r for r in evalr if r['id']==pilot),True)
 for r in sorted(evalr,key=lambda x:x['id']):
  if r['id']==pilot:continue
  z=cache[r['id']];assert sha(z['path'])==z['file_sha256'];old=read(z['path']);row=dict(old)
  row.update(condition='P0_basic',provenance='verified_cache_reuse',source_output_path=z['path'],source_output_sha256=z['file_sha256'],source_binding_sha256=old['binding_sha256'],binding_sha256=binding,prompt_sha256=ref[('P0_basic',r['id'])]['prompt_sha256'],optimizer_updates_during_generation=0)
  out=ROOT/'results/predictions/P0_basic'/(r['id']+'.json');write_new(out,row);reuse_count+=1
  append_ledger(ledger,{'event':'reused','condition':'P0_basic','id':r['id'],'output_sha256':sha(out),'source_output_sha256':z['file_sha256'],'time':utc()})
 # Interleave conditions per image; rotate the fixed condition order, without using labels or scores.
 arms=[a for a in P['arms'] if a!='P0_basic']
 for i,r in enumerate(sorted(evalr,key=lambda x:x['id'])):
  order=arms[i%len(arms):]+arms[:i%len(arms)]
  for condition in order:infer(condition,r)
 assert new_count==323 and reuse_count==45
 terminal={'state':'PASS','time':utc(),'adapter_sha256':adapter_digest(),'base_numeric_sha256':frozen_value_sha(model),'any_gradient':any(p.grad is not None for p in model.parameters()),'requires_grad_count':sum(p.requires_grad for p in model.parameters()),'optimizer_updates':0,'new_generations':new_count,'cache_reused':reuse_count,'elapsed_seconds':time.perf_counter()-started}
 assert terminal['adapter_sha256']==adapter_before and terminal['base_numeric_sha256']==base and not terminal['any_gradient'] and terminal['requires_grad_count']==0
 write_new(ROOT/'results/terminal.json',terminal)
 assert sha(cp['path'])==cp['file_sha256']
 write_new(ROOT/'results/computations_complete.json',{'state':'computations_complete_pending_same_author_audit','time':utc(),'new_generations':new_count,'cache_reused':reuse_count,'total_predictions':368,'optimizer_updates':0})
 print(json.dumps({'event':'computations_complete','new_generations':new_count,'cache_reused':reuse_count}),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  write_new(ROOT/'results'/('failure_%d.json'%os.getpid()),{'state':'failed','time':utc(),'error':repr(e),'traceback':traceback.format_exc(),'pid':os.getpid(),'automatic_retry':False})
  traceback.print_exc();sys.exit(1)
