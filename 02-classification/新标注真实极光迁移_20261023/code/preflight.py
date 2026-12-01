from runtime import *
from metrics import tests
import traceback

def main():
 status={'state':'preflight_loading','pid':os.getpid(),'actual_artificial_started':0,'actual_artificial_completed':0,'real_optimizer_updates':0,'generation_calls':0,'started_utc':utc()};dump(ROOT/'review/preflight_status.json',status)
 checks=tests();model,proc,info=load_model();assert state_sha(trainable(model))==P['reference_initial_full_adapter_sha256'];warm_frozen(model,proc);load_trainable(model,source_state());initial_sha=state_sha(trainable(model));assert initial_sha==P['source_adapter']['adapter_state_sha256'];base_sha=frozen_value_sha(model);assert base_sha=='55656bbb52422c6c62e38a46de278b122a03c60aac39efde97ccfdd515867cea';raw_train=frozen_sha(model)
 inputs=cpu_inputs(proc);dump(ROOT/'data/cpu_input_manifest.json',inputs);examples=[];boxes=[[70,70,150,150],[220,130,300,210],[160,300,240,380]]
 for count in [0,1,2,3]:
  im=Image.new('RGB',(440,440),(15,15,15));d=ImageDraw.Draw(im)
  for b in boxes[:count]:d.rectangle(b,outline=(180,180,180),width=6)
  examples.append(prepare(proc,im,{'width':440,'height':440,'boxes':boxes[:count]}))
 # The scalar/image loss normalization must agree for unequal answer lengths including an empty box answer.
 seed_all(11);toy=torch.nn.Linear(5,17,bias=False,dtype=torch.float64);xs=[torch.randn(n,5,dtype=torch.float64) for n in [3,7,12,18]];ys=[torch.randint(17,(len(x),)) for x in xs]
 g=torch.autograd.grad(sum(torch.nn.functional.cross_entropy(toy(x),y) for x,y in zip(xs,ys))/4,toy.weight)[0];toy.zero_grad()
 for x,y in zip(xs,ys):(torch.nn.functional.cross_entropy(toy(x),y)/4).backward()
 err=float((g-toy.weight.grad).abs().max());assert err<1e-12
 seed_all(26);opt=optimizer(model);sc=scaler();steps=[]
 for i in range(2):
  status['actual_artificial_started']+=1;dump(ROOT/'review/preflight_status.json',status);row=update(model,opt,sc,examples);steps.append(row);status['actual_artificial_completed']+=1
  if i==0:save_checkpoint(ROOT/'review/preflight_resume.pt',model,opt,sc,-1,1,base_sha,initial_sha,'artificial_counts0123')
  else:expected=snapshot(model,opt,sc)
  dump(ROOT/'review/preflight_status.json',status);print(json.dumps({'event':'artificial_update','index':i+1,'loss':row['loss']}),flush=True)
 saved=torch.load(ROOT/'review/preflight_resume.pt',map_location='cpu',weights_only=False);restore(model,opt,sc,saved);status['actual_artificial_started']+=1;dump(ROOT/'review/preflight_status.json',status);update(model,opt,sc,examples);status['actual_artificial_completed']+=1;actual=snapshot(model,opt,sc);exact={k:equal_tree(expected[k],actual[k]) for k in ['adapter','optimizer','scaler','rng']};assert all(exact.values()) and frozen_value_sha(model)==base_sha
 model.gradient_checkpointing_disable();model.eval();e=prepare(proc,im,None)
 with torch.inference_mode():model(**{k:v.cuda() for k,v in e['inputs'].items()},use_cache=False,logits_to_keep=1)
 raw_infer=frozen_sha(model);assert frozen_value_sha(model)==base_sha;load_trainable(model,source_state());assert state_sha(trainable(model))==initial_sha
 status.update(state='preflight_pass',initial_adapter_sha256=initial_sha,frozen_state_sha256=base_sha,raw_frozen_train_sha256=raw_train,raw_frozen_infer_sha256=raw_infer,exact_next_update_after_disk_resume=exact,uniform_image_microbatch_gradient_max_error=err,metric_tests=checks,model_info=info,steps=steps,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,finished_utc=utc(),cpu_inputs_sha256=sha(ROOT/'data/cpu_input_manifest.json'))
 dump(ROOT/'review/preflight.json',status);dump(ROOT/'review/preflight_status.json',status);print(json.dumps({'event':'preflight_pass','actual_artificial_updates':3,'exact':exact}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('review/preflight_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'time':utc()});raise
