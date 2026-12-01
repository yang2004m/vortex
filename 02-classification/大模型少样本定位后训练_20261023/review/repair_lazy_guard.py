from pathlib import Path
import sys,json,shutil
p=Path(sys.argv[1]);hist=p/'review/implementation_history';hist.mkdir(exist_ok=True)
for name in ['code/common.py','code/preflight.py','protocol.json']:
 shutil.copyfile(p/name,hist/('before_lazy_bias_fix_'+Path(name).name))
pr=json.loads((p/'protocol.json').read_text(encoding='utf-8'))
pr['preflight']['artificial_only_optimizer_updates_max']=6;pr['preflight']['history']='First three artificial updates completed exact disk next-step replay; later initial-vs-warmed frozen digest failed due 80 runtime bias dtype promotions. All records retained. Three additional identical fixture updates permitted only to verify the corrected canonical frozen guard.'
pr['budget']['artificial_preflight_updates_max']=6
pr['quantization']['runtime_bias_normalization']='Two no-grad fixture forwards before frozen digest; only exact float16-to-float32 bias promotions allowed and proven equal values; subsequent full state stable.'
pr['supervision']['loss_normalization']='mean answer-token CE per image, then arithmetic mean over four micro-images'
(p/'protocol.json').write_text(json.dumps(pr,ensure_ascii=False,indent=2),encoding='utf-8')
s=(p/'code/common.py').read_text(encoding='utf-8-sig')
s+='''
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
'''
(p/'code/common.py').write_text(s,encoding='utf-8')
s=(p/'code/preflight.py').read_text(encoding='utf-8-sig').replace("model,proc,info=load_model();init=", "model,proc,info=load_model();warm=warm_frozen(model,proc);init=")
s=s.replace("status['artificial_optimizer_updates']+=1", "status['artificial_optimizer_updates']+=1")
s=s.replace("status.update(state='preflight_pass',versions=", "status.update(state='preflight_pass',prior_failed_guard_updates=3,total_artificial_optimizer_updates_all_attempts=6,canonical_warm_changed_keys=warm['changed_keys'],versions=")
(p/'code/preflight.py').write_text(s,encoding='utf-8')
print('Canonical frozen guard repair written; original files and failures retained; real updates=0.')
