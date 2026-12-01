from pathlib import Path
import sys,os,json,traceback
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT/'code'))
from common import *
status={'state':'readonly_mode_transition_diagnostic','pid':os.getpid(),'optimizer_updates':0,'generation_calls':0,'started_utc':utc()}
try:
 lock=json.loads((ROOT/'results/finals.lock.json').read_text(encoding='utf-8'));end=json.loads((ROOT/'results/evaluation_exit.json').read_text(encoding='utf-8'));assert end['exit_code']==1
 ev=json.loads((ROOT/'results/eval_status.json').read_text(encoding='utf-8'));assert ev['generation_calls_started']==ev['generation_calls_completed']==78
 model,proc,info=load_model();warm_frozen(model,proc);assert frozen_sha(model)==lock['frozen_state_sha256']
 r=json.loads((ROOT/'data/eval_fold_2.json').read_text(encoding='utf-8'))['records'][0];example=prepare_record(proc,r,False);inputs={k:v.cuda() for k,v in example['inputs'].items()}
 outcomes=[]
 for final in lock['finals']:
  assert sha(final['path'])==final['file_sha256'];ck=torch.load(final['path'],map_location='cpu',weights_only=False);load_trainable(model,ck['adapter']);assert state_sha(trainable(model))==final['adapter_state_sha256'];del ck
  before={n:{'hash':tensor_sha(v),'dtype':str(v.dtype),'shape':list(v.shape)} for n,v in model.state_dict().items() if '.lora_' not in n};biases={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if n.endswith('.bias') and '.lora_' not in n}
  model.gradient_checkpointing_disable();model.eval()
  with torch.inference_mode():model(**inputs,use_cache=False,logits_to_keep=1,return_dict=True)
  sd=model.state_dict();after={n:{'hash':tensor_sha(v),'dtype':str(v.dtype),'shape':list(v.shape)} for n,v in sd.items() if '.lora_' not in n};changed=[n for n in before if before[n]!=after[n]]
  for n in changed:
   assert n in biases and before[n]['dtype']=='torch.float32' and after[n]['dtype']=='torch.float16',(n,before[n],after[n])
   assert torch.equal(biases[n],sd[n].detach().cpu().float()),n
  assert changed and len(changed)==80
  infer_sha=frozen_sha(model);del sd,biases
  model.train();warm_frozen(model,proc);assert frozen_sha(model)==lock['frozen_state_sha256']
  outcomes.append({'fold':final['fold'],'final_file_sha256':final['file_sha256'],'inference_frozen_state_sha256':infer_sha,'changed_bias_count':len(changed),'all_values_exactly_preserved':True,'no_other_frozen_state_changed':True,'canonical_train_digest_restored_exact':True,'changed_bias_names':changed})
 status.update(state='readonly_mode_transition_pass',outcomes=outcomes,inference_state_same_all_folds=len(set(o['inference_frozen_state_sha256'] for o in outcomes))==1,finished_utc=utc(),limits='Original inference process exited before persisting its terminal state. This audit reproduces mode-dependent dtype transitions from exact finals and proves exact values/other state remain unchanged; it does not claim a byte-for-byte comparison to an unavailable original terminal snapshot.')
 dump(ROOT/'review/mode_transition_diagnostic.json',status);print(json.dumps({'state':status['state'],'changed_bias_count':80,'folds':3,'all_values_exactly_preserved':True,'optimizer_updates':0,'generation_calls':0}),flush=True)
except Exception as e:
 status.update(state='readonly_mode_diagnostic_failed',error=repr(e),traceback=traceback.format_exc());dump(ROOT/'review/mode_transition_diagnostic.json',status);raise
