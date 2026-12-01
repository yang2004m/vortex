from common import *
import traceback
status={'state':'preflight_start','pid':os.getpid(),'artificial_optimizer_updates_started':0,'artificial_optimizer_updates_completed':0,'real_optimizer_updates':0,'generation_calls':0,'started_utc':utc()};dump(ROOT/'review/preflight_status.json',status)
try:
 # Algebraic whole-batch versus microbatch loss/gradient check; no optimizer updates.
 torch.manual_seed(11);toy=torch.nn.Linear(5,17,bias=False,dtype=torch.float64);xs=[torch.randn(n,5,dtype=torch.float64) for n in [5,7,9,5]];ys=[torch.randint(17,(len(x),)) for x in xs];events=[[('stop',3)],[('continue',2),('stop',5)],[('continue',2),('continue',4),('stop',7)],[('stop',3)]];coeff={'continue':2/3,'stop':.5}
 def loss_one(i):
  ce=torch.nn.functional.cross_entropy(toy(xs[i]),ys[i],reduction='none');return ce.mean()+.25*sum(ce[j]*coeff[k] for k,j in events[i])
 g=torch.autograd.grad(sum(loss_one(i) for i in range(4))/4,toy.weight)[0];toy.zero_grad()
 for i in range(4):(loss_one(i)/4).backward()
 error=float((g-toy.weight.grad).abs().max());assert error<1e-12
 model,proc,info=load_model();warm_frozen(model,proc);initial=trainable(model);initial_sha=state_sha(initial);assert initial_sha==P['reference_initial_adapter_sha256'];base_sha=frozen_value_sha(model);raw_train=frozen_sha(model)
 prior=json.loads((Path(P['reference_root']).parent/'多目标均衡_IO恢复_20261023/review/preflight.json').read_text(encoding='utf-8'));assert base_sha==prior['frozen_state_sha256']
 examples=[];boxes=[[70,70,150,150],[220,130,300,210],[160,300,240,380]]
 for count in [1,2,3,1]:
  im=Image.new('RGB',(440,440),(15,15,15));d=ImageDraw.Draw(im)
  for b in boxes[:count]:d.rectangle(b,outline=(180,180,180),width=6)
  e=prepare(proc,im,{'width':440,'height':440,'boxes':boxes[:count]});e['boundary_coefficients']=coeff;examples.append(e)
 opt=optimizer(model);sc=scaler();torch.cuda.reset_peak_memory_stats();steps=[]
 for i in range(2):
  status['artificial_optimizer_updates_started']+=1;dump(ROOT/'review/preflight_status.json',status);torch.cuda.synchronize();t=time.perf_counter();row=update(model,opt,sc,examples);torch.cuda.synchronize();row['seconds']=time.perf_counter()-t;steps.append(row);status['artificial_optimizer_updates_completed']+=1
  if i==0:save_checkpoint(ROOT/'review/preflight_resume.pt',model,opt,sc,-1,1,base_sha,initial_sha,'artificial_boundary_fixture')
  else:expected=snapshot(model,opt,sc)
  dump(ROOT/'review/preflight_status.json',{**status,'steps':steps});print(json.dumps({'event':'artificial_update','index':i+1,**row}),flush=True)
 saved=torch.load(ROOT/'review/preflight_resume.pt',map_location='cpu',weights_only=False);restore(model,opt,sc,saved);status['artificial_optimizer_updates_started']+=1;dump(ROOT/'review/preflight_status.json',status);update(model,opt,sc,examples);status['artificial_optimizer_updates_completed']+=1;actual=snapshot(model,opt,sc);exact={k:equal_tree(expected[k],actual[k]) for k in ['adapter','optimizer','scaler','rng']};assert all(exact.values()) and frozen_value_sha(model)==base_sha
 model.gradient_checkpointing_disable();model.eval();inference=prepare(proc,im,None)
 with torch.inference_mode():model(**{k:v.cuda() for k,v in inference['inputs'].items()},use_cache=False,logits_to_keep=1)
 raw_infer=frozen_sha(model);assert frozen_value_sha(model)==base_sha;warm_frozen(model,proc);assert frozen_value_sha(model)==base_sha and frozen_sha(model)==raw_train;load_trainable(model,initial);assert state_sha(trainable(model))==initial_sha
 status.update(state='preflight_pass',initial_adapter_sha256=initial_sha,frozen_state_sha256=base_sha,raw_frozen_train_sha256=raw_train,raw_frozen_infer_sha256=raw_infer,exact_next_update_after_disk_resume=exact,uniform_plus_boundary_microbatch_gradient_error=error,train_and_infer_exact_frozen_values_pass=True,artificial_counts=[1,2,3,1],boundary_fixture_coefficients=coeff,model_info=info,steps=steps,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,finished_utc=utc())
 dump(ROOT/'review/preflight.json',status);dump(ROOT/'review/preflight_status.json',status);print(json.dumps({'state':'preflight_pass','actual_artificial_updates':3,'exact':exact,'peak_reserved_MiB':status['peak_reserved_MiB']}),flush=True)
except Exception as e:
 status.update(state='preflight_failed',error=repr(e),traceback=traceback.format_exc());dump(ROOT/'review/preflight_status.json',status);dump(ROOT/('review/preflight_failure_'+str(int(time.time()))+'.json'),status);raise
