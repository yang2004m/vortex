from pathlib import Path
import os,sys,json,time,hashlib,random,copy,math,subprocess
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'deps'))
for key,name in [('HF_HOME','cache/hf'),('TORCH_HOME','cache/torch'),('XDG_CACHE_HOME','cache'),('TEMP','tmp'),('TMP','tmp')]:os.environ[key]=str(ROOT/name)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['HF_HUB_DISABLE_XET']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['TOKENIZERS_PARALLELISM']='false'
import torch,numpy as np
from PIL import Image,ImageDraw
P=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
def dump(p,x):
 p=Path(p);assert p.resolve().is_relative_to(ROOT.resolve()),'Write outside new root';p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.writing.'+str(os.getpid()));tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
 for attempt in range(40):
  try:os.replace(tmp,p);break
  except PermissionError:
   if attempt==39:raise
   time.sleep(0.05)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def tensor_sha(t):
 t=t.detach().cpu().contiguous();h=hashlib.sha256();h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.view(torch.uint8).numpy().tobytes());return h.hexdigest()
def state_sha(s):
 h=hashlib.sha256()
 for k in sorted(s):
  h.update(k.encode());h.update(tensor_sha(s[k]).encode())
 return h.hexdigest()
def utc():
 from datetime import datetime,timezone
 return datetime.now(timezone.utc).isoformat()
def gpu():
 try:return subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.total,memory.used,memory.free','--format=csv,noheader,nounits'],text=True).strip()
 except Exception as e:return repr(e)
def seed_all(seed):random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
def rng_state():return {'python':random.getstate(),'numpy':np.random.get_state(),'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all()}
def rng_restore(s):random.setstate(s['python']);np.random.set_state(s['numpy']);torch.set_rng_state(s['torch']);torch.cuda.set_rng_state_all(s['cuda'])
def equal_tree(a,b):
 if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
 if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
 if isinstance(a,dict):return isinstance(b,dict) and set(a)==set(b) and all(equal_tree(a[k],b[k]) for k in a)
 if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
 return a==b
def load_model():
 from transformers import AutoProcessor,Qwen3VLForConditionalGeneration,BitsAndBytesConfig
 from peft import LoraConfig,get_peft_model
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_math_sdp(True)
 seed_all(P['training']['seed'])
 q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_compute_dtype=torch.float16,bnb_4bit_use_double_quant=True)
 model=Qwen3VLForConditionalGeneration.from_pretrained(P['model_path'],quantization_config=q,torch_dtype=torch.float16,device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True,trust_remote_code=False)
 model.requires_grad_(False);seed_all(P['training']['seed'])
 cfg_language=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,bias='none',task_type='CAUSAL_LM',target_modules=P['adapter']['language_target_regex'])
 language_model=get_peft_model(model,cfg_language);language_initial={n:v.detach().cpu().float().clone() for n,v in language_model.named_parameters() if v.requires_grad};assert state_sha(language_initial)==P['reference_initial_adapter_sha256']
 model=language_model.unload();del language_model
 if hasattr(model,'peft_config'):delattr(model,'peft_config')
 model.requires_grad_(False);seed_all(P['treatment']['extra_adapter_init_seed'])
 cfg=LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,bias='none',task_type='CAUSAL_LM',target_modules=P['adapter']['target_regex']);model=get_peft_model(model,cfg)
 with torch.no_grad():
  for n,v in model.named_parameters():
   if v.requires_grad:
    v.data=v.data.float()
    if n in language_initial:v.copy_(language_initial[n].to(v.device))
 assert state_sha({n:v.detach().cpu() for n,v in model.named_parameters() if n in language_initial})==P['reference_initial_adapter_sha256']
 names=[n for n,m in model.named_modules() if hasattr(m,'lora_A') and len(m.lora_A)]
 assert len(names)==P['adapter']['expected_target_modules'],names
 train_names=[n for n,p in model.named_parameters() if p.requires_grad]
 assert train_names and all('.lora_' in n and ('.language_model.' in n or '.visual.merger.' in n) for n in train_names)
 for n,p in model.named_parameters():
  if p.requires_grad:p.data=p.data.float()
 model.config.use_cache=False
 model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 model.train();model.get_base_model().model.visual.eval()
 proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=P['input']['min_pixels'],max_pixels=P['input']['max_pixels'],local_files_only=True,trust_remote_code=False)
 ip=proc.image_processor;ip.min_pixels=P['input']['min_pixels'];ip.max_pixels=P['input']['max_pixels']
 if hasattr(ip,'size'):ip.size={'shortest_edge':ip.min_pixels,'longest_edge':ip.max_pixels}
 return model,proc,{'language_initial_sha256':state_sha(language_initial),'target_modules':names,'trainable_names':train_names,'trainable_elements':sum(p.numel() for p in model.parameters() if p.requires_grad),'model_bytes':model.get_memory_footprint(),'base_dtypes':sorted(set(str(p.dtype) for p in model.parameters() if not p.requires_grad))}
def trainable(model):return {n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
def load_trainable(model,s):
 params={n:p for n,p in model.named_parameters() if p.requires_grad}
 assert set(params)==set(s),('Adapter key mismatch',set(params)^set(s))
 with torch.no_grad():
  for n,p in params.items():assert p.shape==s[n].shape and p.dtype==s[n].dtype;p.copy_(s[n].to(p.device))
 assert state_sha(trainable(model))==state_sha(s)
def frozen_sha(model):return state_sha({n:v for n,v in model.state_dict().items() if '.lora_' not in n})
def processor_prefix(proc):
 msgs=[{'role':'user','content':[{'type':'image'},{'type':'text','text':P['prompt']}]}]
 return proc.apply_chat_template(msgs,tokenize=False,add_generation_prompt=True)
def target_text(r):
 w,h=r['width'],r['height'];boxes=sorted(r['boxes'],key=lambda b:tuple(b))
 boxes=[[int(round(b[0]*1000/w)),int(round(b[1]*1000/h)),int(round(b[2]*1000/w)),int(round(b[3]*1000/h))] for b in boxes]
 assert all(0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000 for b in boxes)
 return json.dumps(boxes,separators=(', ', ': '))
def prepare(proc,image,r=None):
 prefix=processor_prefix(proc)
 if r is None:
  inputs=proc(text=[prefix],images=[image],return_tensors='pt');answer_len=None;target=None
 else:
  target=target_text(r);full=prefix+target+'<|im_end|>\n'
  inputs=proc(text=[full],images=[image],return_tensors='pt')
  pre=proc(text=[prefix],images=[image],return_tensors='pt')['input_ids']
  assert torch.equal(inputs['input_ids'][:,:pre.shape[1]],pre),'Prefix BPE boundary mismatch'
  answer_len=inputs['input_ids'].shape[1]-pre.shape[1]
  assert 1<answer_len<=160 and (inputs['input_ids'][0,-answer_len:]==proc.tokenizer.convert_tokens_to_ids('<|im_end|>')).any()
 grid=inputs['image_grid_thw'].tolist();assert grid==[[1,28,28]],grid
 inp_sha=state_sha(inputs)
 return {'inputs':inputs,'answer_len':answer_len,'target':target,'input_sha256':inp_sha,'grid':grid}
def prepare_record(proc,r,supervised=True):
 assert sha(r['path'])==r['sha256'];im=Image.open(r['path']).convert('RGB');assert list(im.size)==[r['width'],r['height']]
 return prepare(proc,im,r if supervised else None)
def optimizer(model):return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=P['training']['lr'],betas=tuple(P['training']['betas']),weight_decay=P['training']['weight_decay'])
def scaler():return torch.amp.GradScaler('cuda',init_scale=128.0,growth_interval=2000)
def update(model,opt,scale,examples):
 assert len(examples)==P['training']['effective_batch'];model.train();model.get_base_model().model.visual.eval();opt.zero_grad(set_to_none=True);losses=[];weights=[float(e.get('weight',1.0)) for e in examples];assert all(math.isfinite(w) and w>0 for w in weights)
 for index,e in enumerate(examples):
  inp={k:v.to('cuda:0') for k,v in e['inputs'].items()};n=e['answer_len'];assert n is not None
  with torch.autocast('cuda',dtype=torch.float16):
   out=model(**inp,use_cache=False,logits_to_keep=n+1,return_dict=True)
   y=inp['input_ids'][:,-n:]
   assert out.logits.shape[1]==n+1
   loss=torch.nn.functional.cross_entropy(out.logits[:,:-1,:].float().reshape(-1,out.logits.shape[-1]),y.reshape(-1))
  if not torch.isfinite(loss):raise FloatingPointError('Nonfinite supervised loss')
  losses.append(float(loss.detach()));scale.scale(loss*weights[index]/len(examples)).backward();del out,loss,inp,y
 scale.unscale_(opt)
 params=[p for p in model.parameters() if p.requires_grad]
 assert all(p.grad is None or torch.isfinite(p.grad).all() for p in params),'Nonfinite adapter gradients'
 nonzero=sum(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in params)
 if not nonzero:raise RuntimeError('All adapter gradients zero')
 assert all(p.grad is None for p in model.parameters() if not p.requires_grad),'Frozen base gradient unexpectedly present'
 norm=torch.nn.utils.clip_grad_norm_(params,P['training']['grad_clip'],error_if_nonfinite=True)
 scale_before=scale.get_scale();scale.step(opt);scale.update()
 assert scale.get_scale()>=scale_before,'AMP skipped optimizer update'
 return {'loss':sum(w*l for w,l in zip(weights,losses))/len(losses),'unweighted_loss':sum(losses)/len(losses),'image_weights':weights,'image_losses':losses,'grad_norm':float(norm),'nonzero_gradient_tensors':nonzero,'amp_scale':scale.get_scale()}
def save_checkpoint(path,model,opt,scale,fold,step,base_sha,initial_sha,order_sha):
 obj={'schema':1,'kind':'full LoRA adapter keys plus optimizer/scaler/RNG; frozen base reconstructed from signed assets','fold':fold,'step':step,'adapter':trainable(model),'optimizer':opt.state_dict(),'scaler':scale.state_dict(),'rng':rng_state(),'frozen_state_sha256':base_sha,'initial_adapter_sha256':initial_sha,'order_sha256':order_sha,'protocol_sha256':sha(ROOT/'protocol.json')}
 tmp=path.with_suffix('.writing');torch.save(obj,tmp);os.replace(tmp,path);return {'path':str(path),'file_sha256':sha(path),'adapter_state_sha256':state_sha(obj['adapter']),'step':step,'fold':fold}
def snapshot(model,opt,scale):return {'adapter':trainable(model),'optimizer':copy.deepcopy(opt.state_dict()),'scaler':copy.deepcopy(scale.state_dict()),'rng':rng_state()}
def restore(model,opt,scale,s):load_trainable(model,s['adapter']);opt.load_state_dict(s['optimizer']);scale.load_state_dict(s['scaler']);rng_restore(s['rng']);opt.zero_grad(set_to_none=True)
def plans(fold,records):
 rng=random.Random(P['training']['seed']+100*fold);pool=[]
 while len(pool)<P['training']['updates_each']*P['training']['effective_batch']:
  epoch=list(range(len(records)));rng.shuffle(epoch);pool.extend(epoch)
 return [[records[j]['id'] for j in pool[i:i+4]] for i in range(0,P['training']['updates_each']*4,4)]
def verify_source_files():
 manifest=json.loads((Path(P['source_smoke_root'])/'asset_manifest.json').read_text(encoding='utf-8'));assert manifest['revision']==P['revision']
 for ent in manifest['entries']:
  q=Path(P['model_path'])/ent['name'];assert q.stat().st_size==ent['bytes'];assert sha(q)==ent['sha256'],ent['name']
 return {'asset_manifest_sha256':sha(Path(P['source_smoke_root'])/'asset_manifest.json'),'files':len(manifest['entries'])}

def warm_frozen(model,proc):
 before={n:{'sha256':tensor_sha(v),'dtype':str(v.dtype),'shape':list(v.shape)} for n,v in model.state_dict().items() if '.lora_' not in n}
 biases={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if n.endswith('.bias') and '.lora_' not in n}
 im=Image.new('RGB',(440,440),(15,15,15));ImageDraw.Draw(im).rectangle([110,110,330,330],outline=(180,180,180),width=7)
 e=prepare(proc,im,{'width':440,'height':440,'boxes':[[110,110,330,330]]})
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):model(**{k:v.cuda() for k,v in e['inputs'].items()},use_cache=False,logits_to_keep=e['answer_len']+1)
 sd=model.state_dict();after={n:{'sha256':tensor_sha(v),'dtype':str(v.dtype),'shape':list(v.shape)} for n,v in sd.items() if '.lora_' not in n}
 assert set(before)==set(after)
 changed=[n for n in before if before[n]!=after[n]]
 for n in changed:
  assert n in biases and before[n]['dtype']=='torch.float16' and after[n]['dtype']=='torch.float32',(n,before[n],after[n])
  assert torch.equal(biases[n].float(),sd[n].detach().cpu()),n
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):model(**{k:v.cuda() for k,v in e['inputs'].items()},use_cache=False,logits_to_keep=e['answer_len']+1)
 second={n:{'sha256':tensor_sha(v),'dtype':str(v.dtype),'shape':list(v.shape)} for n,v in model.state_dict().items() if '.lora_' not in n}
 assert after==second,'Frozen state not stable after warm-up'
 receipt={'state':'exact_lazy_bias_promotions_verified','optimizer_updates':0,'changed_keys':changed,'changed_count':len(changed),'all_changed_bias_values_exact':True,'second_forward_entire_frozen_state_identical':True,'before':before,'canonical':after,'pid':os.getpid(),'time':utc()}
 dump(ROOT/('review/warm_frozen_'+str(os.getpid())+'.json'),receipt)
 del sd,biases,e;torch.cuda.empty_cache();return receipt

def frozen_value_sha(model):
 allowed=set(json.loads((ROOT/'data/runtime_bias_contract.json').read_text(encoding='utf-8'))['allowed_exact_dtype_transition_keys']);original=model.state_dict();sd={canonical_frozen_name(n):v for n,v in original.items()};assert len(sd)==len(original) and allowed.issubset(sd)
 h=hashlib.sha256()
 for n in sorted(sd):
  if '.lora_' in n:continue
  v=sd[n];h.update(n.encode())
  if n in allowed:
   assert v.dtype in [torch.float16,torch.float32]
   x=v.detach().cpu();half=x.half();assert torch.equal(x.float(),half.float()),'Inexact frozen bias change: '+n
   h.update(tensor_sha(half).encode())
  else:h.update(tensor_sha(v).encode())
 return h.hexdigest()

def canonical_frozen_name(name):
 for layer in ['linear_fc1','linear_fc2']:
  prefix='base_model.model.model.visual.merger.'+layer+'.base_layer.'
  if name.startswith(prefix):return prefix.replace('.base_layer.','.')+name[len(prefix):]
 return name
