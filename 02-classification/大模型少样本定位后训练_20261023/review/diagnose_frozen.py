from common import *
import traceback
status={'state':'readonly_frozen_hash_diagnostic','optimizer_updates':0,'pid':os.getpid(),'started_utc':utc()}
try:
 model,proc,info=load_model()
 def info_state():return {n:{'sha256':tensor_sha(v),'shape':list(v.shape),'dtype':str(v.dtype)} for n,v in model.state_dict().items() if '.lora_' not in n}
 a=info_state()
 im=Image.new('RGB',(440,440),(15,15,15));ImageDraw.Draw(im).rectangle([110,110,330,330],outline=(180,180,180),width=7)
 e=prepare(proc,im,{'width':440,'height':440,'boxes':[[110,110,330,330]]})
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):model(**{k:v.cuda() for k,v in e['inputs'].items()},use_cache=False,logits_to_keep=e['answer_len']+1)
 b=info_state()
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):model(**{k:v.cuda() for k,v in e['inputs'].items()},use_cache=False,logits_to_keep=e['answer_len']+1)
 c=info_state()
 changes=[{'name':n,'before':a[n],'after_first':b[n],'after_second':c[n]} for n in a if a[n]!=b[n] or b[n]!=c[n]]
 status.update(state='readonly_diagnostic_complete',changed_keys=changes,second_forward_stable=b==c,first_before_sha256=hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest(),model_info=info,finished_utc=utc())
 dump(ROOT/'review/frozen_lazy_diagnostic.json',status);print(json.dumps({'changed_key_count':len(changes),'second_stable':b==c,'first_ten':changes[:10]}),flush=True)
except Exception as e:status.update(state='diagnostic_failed',error=repr(e),traceback=traceback.format_exc());dump(ROOT/'review/frozen_lazy_diagnostic.json',status);raise

