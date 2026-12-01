from common import *
import traceback,importlib.metadata
status={'state':'preflight_loading','pid':os.getpid(),'artificial_optimizer_updates':0,'real_optimizer_updates':0,'gpu_before':gpu(),'started_utc':utc()};dump(ROOT/'review/preflight_status.json',status)
try:
 torch.cuda.reset_peak_memory_stats();t0=time.perf_counter()
 model,proc,info=load_model();warm=warm_frozen(model,proc);init=trainable(model);init_sha=state_sha(init);base_sha=frozen_sha(model)
 im=Image.new('RGB',(440,440),(15,15,15));draw=ImageDraw.Draw(im);draw.rectangle([110,110,330,330],outline=(180,180,180),width=7)
 r={'width':440,'height':440,'boxes':[[110,110,330,330]]};example=prepare(proc,im,r)
 opt=optimizer(model);scale=scaler();steps=[]
 for idx in range(2):
  torch.cuda.synchronize();start=time.perf_counter();s=update(model,opt,scale,[example]*4);torch.cuda.synchronize();s['seconds']=time.perf_counter()-start;steps.append(s);status['artificial_optimizer_updates']+=1
  if idx==0:resume=snapshot(model,opt,scale);save_checkpoint(ROOT/'review/preflight_resume.pt',model,opt,scale,-1,1,base_sha,init_sha,'artificial_fixture')
  else:expected=snapshot(model,opt,scale)
  status.update(state='preflight_update_completed',updates=steps,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20);dump(ROOT/'review/preflight_status.json',status);print(json.dumps({'event':'preflight_update','index':idx+1,**s}),flush=True)
 disk=torch.load(ROOT/'review/preflight_resume.pt',map_location='cpu',weights_only=False)
 restore(model,opt,scale,disk)
 # map_location=cpu loads saved CUDA RNG state as CPU byte tensors as required.
 actual=update(model,opt,scale,[example]*4);status['artificial_optimizer_updates']+=1;got=snapshot(model,opt,scale)
 exact={k:equal_tree(expected[k],got[k]) for k in ['adapter','optimizer','scaler','rng']}
 assert all(exact.values()),exact
 assert frozen_sha(model)==base_sha
 load_trainable(model,init);assert state_sha(trainable(model))==init_sha
 status.update(state='preflight_pass',prior_failed_guard_updates=3,total_artificial_optimizer_updates_all_attempts=6,canonical_warm_changed_keys=warm['changed_keys'],versions={k:importlib.metadata.version(k) for k in ['torch','transformers','peft','bitsandbytes','accelerate']},model_info=info,exact_next_update_after_disk_resume=exact,initial_adapter_sha256=init_sha,frozen_state_sha256=base_sha,base_unchanged=True,artificial_only=True,real_optimizer_updates=0,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,mean_update_seconds=sum(s['seconds'] for s in steps)/len(steps),input_grid=example['grid'],answer_tokens=example['answer_len'],target=example['target'],estimated_formal_update_seconds=sum(s['seconds'] for s in steps)/len(steps)*180,elapsed_seconds=time.perf_counter()-t0,finished_utc=utc(),gpu_after=gpu())
 dump(ROOT/'review/preflight.json',status);dump(ROOT/'review/preflight_status.json',status);print(json.dumps({'event':'preflight_pass','peak_reserved_MiB':status['peak_reserved_MiB'],'mean_update_seconds':status['mean_update_seconds'],'exact_restore':exact}),flush=True)
except Exception as e:
 status.update(state='preflight_failed',error=repr(e),traceback=traceback.format_exc(),finished_utc=utc(),gpu_at_failure=gpu());dump(ROOT/'review/preflight_status.json',status);dump(ROOT/('review/preflight_failure_'+str(int(time.time()))+'.json'),status);traceback.print_exc();sys.exit(1)
