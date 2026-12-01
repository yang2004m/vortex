from common import *
import traceback,importlib.metadata
status={'state':'preflight_start','pid':os.getpid(),'artificial_optimizer_updates':0,'real_optimizer_updates':0,'generation_calls':0,'started_utc':utc()};dump(ROOT/'review/preflight_status.json',status)
try:
 # Independent CPU test of fixed-denominator weighted gradient accumulation.
 torch.manual_seed(11);toy=torch.nn.Linear(5,3,bias=False,dtype=torch.float64);x=torch.randn(4,5,dtype=torch.float64);y=torch.tensor([0,1,2,0]);w=torch.tensor([1,2,3,1],dtype=torch.float64)/1.75
 full=(torch.nn.functional.cross_entropy(toy(x),y,reduction='none')*w).mean();g=torch.autograd.grad(full,toy.weight)[0];toy.zero_grad()
 for i in range(4):(torch.nn.functional.cross_entropy(toy(x[i:i+1]),y[i:i+1])*w[i]/4).backward()
 assert torch.max(torch.abs(g-toy.weight.grad)).item()<1e-12
 status['weighted_microbatch_gradient_max_error']=torch.max(torch.abs(g-toy.weight.grad)).item()
 model,proc,info=load_model();warm_frozen(model,proc);initial=trainable(model);initial_sha=state_sha(initial);assert info['language_initial_sha256']==P['reference_initial_adapter_sha256'];base_sha=frozen_value_sha(model);raw_train=frozen_sha(model)
 examples=[]
 boxes=[[70,70,150,150],[220,130,300,210],[160,300,240,380]]
 for count in [1,2,3,1]:
  im=Image.new('RGB',(440,440),(15,15,15));d=ImageDraw.Draw(im)
  for b in boxes[:count]:d.rectangle(b,outline=(180,180,180),width=6)
  r={'width':440,'height':440,'boxes':boxes[:count]};e=prepare(proc,im,r);e['weight']=1.0;examples.append(e)
 opt=optimizer(model);sc=scaler();torch.cuda.reset_peak_memory_stats();steps=[]
 for i in range(2):
  torch.cuda.synchronize();t=time.perf_counter();row=update(model,opt,sc,examples);torch.cuda.synchronize();row['seconds']=time.perf_counter()-t;steps.append(row);status['artificial_optimizer_updates']+=1
  if i==0:
   visual_grad={n:float(v.grad.abs().sum()) for n,v in model.named_parameters() if '.visual.merger.' in n and '.lora_B.' in n};assert len(visual_grad)==2 and all(v>0 for v in visual_grad.values());status['visual_merger_B_gradients']=visual_grad
   save_checkpoint(ROOT/'review/preflight_resume.pt',model,opt,sc,-1,1,base_sha,initial_sha,'artificial_weighted_fixture')
  else:expected=snapshot(model,opt,sc)
  dump(ROOT/'review/preflight_status.json',{**status,'steps':steps});print(json.dumps({'event':'artificial_update','index':i+1,**row}),flush=True)
 saved=torch.load(ROOT/'review/preflight_resume.pt',map_location='cpu',weights_only=False);restore(model,opt,sc,saved);update(model,opt,sc,examples);status['artificial_optimizer_updates']+=1;actual=snapshot(model,opt,sc)
 exact={k:equal_tree(expected[k],actual[k]) for k in ['adapter','optimizer','scaler','rng']};assert all(exact.values()) and frozen_value_sha(model)==base_sha
 model.gradient_checkpointing_disable();model.eval();inference=prepare(proc,im,None)
 with torch.inference_mode():model(**{k:v.cuda() for k,v in inference['inputs'].items()},use_cache=False,logits_to_keep=1)
 raw_infer=frozen_sha(model);assert frozen_value_sha(model)==base_sha
 warm_frozen(model,proc);assert frozen_value_sha(model)==base_sha and frozen_sha(model)==raw_train
 load_trainable(model,initial);assert state_sha(trainable(model))==initial_sha
 status.update(state='preflight_pass',initial_adapter_sha256=initial_sha,frozen_state_sha256=base_sha,raw_frozen_train_sha256=raw_train,raw_frozen_infer_sha256=raw_infer,exact_next_update_after_disk_resume=exact,train_and_infer_exact_frozen_values_pass=True,artificial_counts=[1,2,3,1],artificial_weights=[e['weight'] for e in examples],model_info=info,language_initial_sha256=info['language_initial_sha256'],steps=steps,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,finished_utc=utc(),versions={n:importlib.metadata.version(n) for n in ['torch','transformers','peft','bitsandbytes','accelerate']})
 dump(ROOT/'review/preflight.json',status);dump(ROOT/'review/preflight_status.json',status);print(json.dumps({'state':'preflight_pass','updates':3,'exact':exact,'weighted_microbatch_gradient_max_error':status['weighted_microbatch_gradient_max_error'],'peak_reserved_MiB':status['peak_reserved_MiB']}),flush=True)
except Exception as e:
 status.update(state='preflight_failed',error=repr(e),traceback=traceback.format_exc());dump(ROOT/'review/preflight_status.json',status);dump(ROOT/('review/preflight_failure_'+str(int(time.time()))+'.json'),status);raise
