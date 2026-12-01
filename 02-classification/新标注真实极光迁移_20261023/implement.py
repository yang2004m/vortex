from pathlib import Path
import ast,json,hashlib
ROOT=Path(__file__).resolve().parent
p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'));p['scoring']['comparison']='strict IoU>threshold; one-to-one global highest IoU greedy; counts pooled separately over dev9 and test11 before F1';p['reference_initial_full_adapter_sha256']='73bd95f018503b7e457a7062dce7a70ac7fb7b79aabc0182f23b344e387627b6';(ROOT/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8')
# Reuse the tested original uniform image/token CE implementation and visual-merger loader verbatim.
s=(ROOT/'code/common.py').read_text(encoding='utf-8')
s=s.replace("p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name", "p=Path(p);assert p.resolve().is_relative_to(ROOT.resolve()),'Write outside new root';p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name")
(ROOT/'code/common.py').write_text(s,encoding='utf-8')

def write(name,text):(ROOT/'code'/name).write_text(text,encoding='utf-8')
write('metrics.py',r'''import json,math,re

def parse(raw,w,h,repair=False):
 text=raw.strip();changed=False
 if repair:
  m=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',text,re.S|re.I)
  if m:text=m.group(1).strip();changed=True
 try:q=json.loads(text)
 except Exception:return {'boxes':[],'json_ok':False,'schema_ok':False,'invalid_boxes':0,'format_repaired':changed}
 if repair and isinstance(q,list) and len(q)==4 and all(isinstance(t,(int,float)) and not isinstance(t,bool) for t in q):q=[q];changed=True
 if not isinstance(q,list):return {'boxes':[],'json_ok':True,'schema_ok':False,'invalid_boxes':0,'format_repaired':changed}
 boxes=[];invalid=0
 for b in q:
  if not (isinstance(b,list) and len(b)==4 and all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in b) and 0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000):invalid+=1;continue
  boxes.append([b[0]*w/1000,b[1]*h/1000,b[2]*w/1000,b[3]*h/1000])
 return {'boxes':boxes,'json_ok':True,'schema_ok':invalid==0,'invalid_boxes':invalid,'format_repaired':changed}

def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
 return inter/u if u>0 else 0.

def match(pred,gt,threshold=.5):
 pairs=sorted([(iou(p,g),i,j) for i,p in enumerate(pred) for j,g in enumerate(gt)],key=lambda x:(-x[0],x[1],x[2]));seen_p=set();seen_g=set();hits=[]
 for v,i,j in pairs:
  if v>threshold and i not in seen_p and j not in seen_g:seen_p.add(i);seen_g.add(j);hits.append({'prediction':i,'gt':j,'iou':v})
 tp=len(hits);return {'tp':tp,'fp':len(pred)-tp,'fn':len(gt)-tp,'matches':hits,'missed_gt':[j for j in range(len(gt)) if j not in seen_g],'unmatched_pred':[i for i in range(len(pred)) if i not in seen_p]}

def aggregate(rows):
 tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows);gt=tp+fn
 return {'images':len(rows),'tp':tp,'fp':fp,'fn':fn,'gt':gt,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/gt if gt else None,'f1':2*tp/(2*tp+fp+fn) if gt else None}

def tests():
 assert match([[0,0,2,1]],[[0,0,1,1]],.5)['tp']==0
 assert match([[0,0,1,1],[0,0,1,1]],[[0,0,1,1]],.5)['fp']==1
 assert match([],[[0,0,1,1]],.5)['fn']==1
 assert aggregate([match([],[])])['f1'] is None
 assert not parse('[[true,0,1,1]]',440,440)['schema_ok']
 assert not parse('[[0,0,NaN,1]]',440,440)['schema_ok']
 assert parse('[]',440,440)['schema_ok'] and parse('[]',440,440)['boxes']==[]
 assert not parse('[0,0,1000,1000]',440,440)['schema_ok']
 assert len(parse('[0,0,1000,1000]',440,440,True)['boxes'])==1
 assert match([[0,0,2,2],[3,3,4,4]],[[0,0,2,2],[3,3,4,4]])['tp']==2
 return {'meaningful_metric_tests':10,'pass':True,'strict_IoU_boundary':True,'negative_F1_recall_null':True}
''')
write('runtime.py',r'''from common import *

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def verify_binding():
 p=ROOT/'binding.json';b=read(p)
 for e in b['files']:
  q=Path(e['path']);assert q.is_file() and q.stat().st_size==e['bytes'] and sha(q)==e['sha256'],str(q)
 return sha(p)

def source_state():
 f=P['source_adapter'];assert sha(f['path'])==f['file_sha256'];ck=torch.load(f['path'],map_location='cpu',weights_only=False);assert ck['fold']==0 and ck['step']==60 and state_sha(ck['adapter'])==f['adapter_state_sha256'];return ck['adapter']

def journal(path,row):
 with Path(path).open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())

def all_train():return read(ROOT/'data/train_legacy26.json')['records']+read(ROOT/'data/labels_train.json')['records']

def cpu_inputs(proc):
 rows=[]
 for r in all_train():
  e=prepare_record(proc,r,True);assert json.loads(e['target'])==sorted(json.loads(target_text(r)));
  if not r['boxes']:assert e['target']=='[]' and r.get('human_confirmation') and r.get('full_image_review')
  rows.append({'id':r['id'],'group_id':r['group_id'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'target':e['target'],'answer_tokens':e['answer_len'],'gt_count':len(r['boxes']),'kind':'supervised_train'})
 for split in ['dev','test']:
  for r in read(ROOT/('data/infer_'+split+'.json'))['records']:
   assert 'boxes' not in r;e=prepare_record(proc,r,False);assert e['target'] is None and e['answer_len'] is None
   rows.append({'id':r['id'],'group_id':r['group_id'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'kind':'GT_free_'+split})
 return {'records':rows,'training_pool':48,'eval_GT_free':20,'no_real_optimizer_updates':True}
''')
write('preflight.py',r'''from runtime import *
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
''')
write('train.py',r'''from runtime import *
import traceback,shutil

def main():
 binding=verify_binding();pre=read(ROOT/'review/preflight.json');assert pre['state']=='preflight_pass';assert not (ROOT/'results/finals.lock.json').exists();assert not (ROOT/'results/optimizer_journal.jsonl').exists(),'No duplicate or unbudgeted replay'
 status={'state':'training_loading','started_utc':utc(),'pid':os.getpid(),'binding_sha256':binding,'optimizer_updates_started':0,'optimizer_updates_completed':0,'generation_calls':0,'gpu_before':gpu()};dump(ROOT/'results/train_status.json',status)
 start=time.perf_counter();model,proc,info=load_model();warm_frozen(model,proc);initial=source_state();load_trainable(model,initial);initial_sha=state_sha(initial);base_sha=frozen_value_sha(model);assert initial_sha==pre['initial_adapter_sha256'] and base_sha==pre['frozen_state_sha256'];dump(ROOT/'results/initialization.json',{'source_sha256':P['source_adapter']['file_sha256'],'initial_adapter_sha256':initial_sha,'frozen_state_sha256':base_sha,'model_info':info})
 allr=all_train();byid={r['id']:r for r in allr};held={r['group_id'] for s in ['dev','test'] for r in read(ROOT/('data/infer_'+s+'.json'))['records']};assert set(r['group_id'] for r in allr).isdisjoint(held)
 cache={r['id']:prepare_record(proc,r,True) for r in allr};refs={r['id']:r for r in read(ROOT/'data/cpu_input_manifest.json')['records'] if r['kind']=='supervised_train'}
 for i,e in cache.items():assert e['input_sha256']==refs[i]['input_sha256'] and e['target']==refs[i]['target']
 finals=[];ledger=ROOT/'results/optimizer_journal.jsonl'
 for ai,arm in enumerate(P['arms']):
  out=ROOT/'results'/arm;out.mkdir(exist_ok=True);load_trainable(model,initial);seed_all(26);opt=optimizer(model);sc=scaler();order=read(ROOT/('data/plan_'+arm+'.json'))['ids_by_update'];assert len(order)==60;order_sha=sha(ROOT/('data/plan_'+arm+'.json'));history=[]
  torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
  for step,ids in enumerate(order,1):
   assert len(ids)==4 and status['optimizer_updates_started']<120 and shutil.disk_usage(ROOT).free/2**30>=20
   if time.perf_counter()-start>P['budget']['formal_wall_seconds_max']:raise TimeoutError('fixed training wall budget')
   status.update(state='training',arm=arm,step_started=step);status['optimizer_updates_started']+=1;dump(ROOT/'results/train_status.json',status)
   journal(ledger,{'event':'started','arm':arm,'step':step,'ids':ids,'groups':[byid[i]['group_id'] for i in ids],'input_sha256':[cache[i]['input_sha256'] for i in ids],'gt_counts':[len(byid[i]['boxes']) for i in ids],'time':utc()})
   torch.cuda.synchronize();t=time.perf_counter();row=update(model,opt,sc,[cache[i] for i in ids]);torch.cuda.synchronize();row.update(arm=arm,step=step,ids=ids,seconds=time.perf_counter()-t,peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20);history.append(row);status['optimizer_updates_completed']+=1;journal(ledger,{'event':'completed',**row,'time':utc()});status.update(step_completed=step,last_loss=row['loss'],elapsed_seconds=time.perf_counter()-start);dump(ROOT/'results/train_status.json',status);dump(out/'run_status.json',status)
   if step in [20,40,60]:receipt=save_checkpoint(out/('step_'+str(step)+'.pt'),model,opt,sc,ai,step,base_sha,initial_sha,order_sha);receipt['arm']=arm;dump(out/('step_'+str(step)+'_receipt.json'),receipt)
   if step%10==0:print(json.dumps({'event':'training_progress','arm':arm,'step':step,'loss':row['loss'],'actual_updates':status['optimizer_updates_completed']}),flush=True)
  assert frozen_value_sha(model)==base_sha
  final=out/'final.pt';shutil.copyfile(out/'step_60.pt',final);receipt.update(path=str(final),file_sha256=sha(final));finals.append(receipt);dump(out/'training_history.json',history);dump(out/'run_status.json',{'state':'complete','arm':arm,'updates':60,'source_adapter_sha256':initial_sha,'final':receipt,'frozen_base_unchanged':True});del opt,sc;model.zero_grad(set_to_none=True);torch.cuda.empty_cache()
 assert status['optimizer_updates_started']==status['optimizer_updates_completed']==120
 lock={'state':'both_final60_locked_before_eval','finals':finals,'frozen_source':P['source_adapter'],'initial_adapter_sha256':initial_sha,'frozen_state_sha256':base_sha,'binding_sha256':binding,'optimizer_updates':120,'generation_calls_before_lock':0,'locked_utc':utc()};dump(ROOT/'results/finals.lock.json',lock);status.update(state='training_complete',finished_utc=utc(),elapsed_seconds=time.perf_counter()-start,final_lock_sha256=sha(ROOT/'results/finals.lock.json'));dump(ROOT/'results/train_status.json',status);print(json.dumps({'event':'training_complete','actual_updates':120}),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/train_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'pid':os.getpid(),'time':utc()});raise
''')
write('evaluate.py',r'''from runtime import *
from transformers import StoppingCriteria,StoppingCriteriaList
import traceback
class WallStop(StoppingCriteria):
 def __init__(self,seconds):self.start=time.perf_counter();self.limit=seconds;self.hit=False
 def __call__(self,input_ids,scores,**kwargs):self.hit=time.perf_counter()-self.start>=self.limit;return self.hit

def main():
 binding=verify_binding();lock=read(ROOT/'results/finals.lock.json');pre=read(ROOT/'review/preflight.json');assert lock['optimizer_updates']==120 and lock['generation_calls_before_lock']==0 and lock['binding_sha256']==binding
 out=ROOT/'results/predictions';out.mkdir(exist_ok=True);assert not list(out.glob('*.json')),'No duplicate generation'
 refs={r['id']:r for r in read(ROOT/'data/cpu_input_manifest.json')['records'] if r['kind'].startswith('GT_free_')}
 status={'state':'evaluation_loading','pid':os.getpid(),'started_utc':utc(),'generation_calls_started':0,'generation_calls_completed':0,'optimizer_updates':0,'binding_sha256':binding,'final_lock_sha256':sha(ROOT/'results/finals.lock.json')};dump(ROOT/'results/eval_status.json',status)
 model,proc,info=load_model();warm_frozen(model,proc);assert frozen_value_sha(model)==lock['frozen_state_sha256'];model.gradient_checkpointing_disable();model.eval()
 variants=[{'arm':'frozen_source_fold0',**P['source_adapter']}]+[{'arm':f['arm'],**f} for f in lock['finals']];outputs=[];checks=[]
 for split in ['dev','test']:
  if split=='test':
   assert len(outputs)==27 and all(r['split']=='dev' for r in outputs);assert verify_binding()==binding
   dump(ROOT/'results/test_release.json',{'state':'test_once_released','locked_final_sha256':sha(ROOT/'results/finals.lock.json'),'all27_dev_raw_outputs_persisted':True,'no_dev_weight_or_config_selection':True,'binding_sha256':binding,'time':utc()})
  records=read(ROOT/('data/infer_'+split+'.json'))['records'];assert all('boxes' not in r for r in records)
  for final in variants:
   assert sha(final['path'])==final['file_sha256'];ck=torch.load(final['path'],map_location='cpu',weights_only=False);load_trainable(model,ck['adapter']);assert state_sha(trainable(model))==final['adapter_state_sha256'];del ck
   for r in sorted(records,key=lambda r:r['id']):
    e=prepare_record(proc,r,False);assert e['input_sha256']==refs[r['id']]['input_sha256'];inp={k:v.cuda() for k,v in e['inputs'].items()};status['generation_calls_started']+=1;assert status['generation_calls_started']<=60;status.update(state='generating',split=split,arm=final['arm'],current_id=r['id']);dump(ROOT/'results/eval_status.json',status);torch.cuda.empty_cache();stop=WallStop(90);torch.cuda.synchronize();t=time.perf_counter()
    with torch.inference_mode():g=model.generate(**inp,max_new_tokens=160,do_sample=False,num_beams=1,use_cache=True,stopping_criteria=StoppingCriteriaList([stop]))
    torch.cuda.synchronize();tokens=g[:,inp['input_ids'].shape[1]:];raw=proc.batch_decode(tokens,skip_special_tokens=True,clean_up_tokenization_spaces=False)[0]
    row={'id':r['id'],'filename':Path(r['path']).name,'arm':final['arm'],'split':split,'group_id':r['group_id'],'image_sha256':r['sha256'],'width':r['width'],'height':r['height'],'raw_output':raw,'generated_tokens':int(tokens.shape[1]),'seconds':time.perf_counter()-t,'input_sha256':e['input_sha256'],'grid':e['grid'],'wall_stop_hit':stop.hit,'token_cap_hit':int(tokens.shape[1])>=160,'final_file_sha256':final['file_sha256'],'final_adapter_sha256':final['adapter_state_sha256'],'binding_sha256':binding};dump(out/(split+'_'+final['arm']+'_'+r['id']+'.json'),row);outputs.append(row);status['generation_calls_completed']+=1;dump(ROOT/'results/eval_status.json',status);print(json.dumps({'event':'image_done','split':split,'arm':final['arm'],'calls':len(outputs),'tokens':row['generated_tokens']}),flush=True);del inp,g,tokens;torch.cuda.empty_cache()
   check={'split':split,'arm':final['arm'],'adapter_state_sha256':state_sha(trainable(model)),'raw_frozen_state_sha256':frozen_sha(model),'canonical_exact_frozen_state_sha256':frozen_value_sha(model)};dump(ROOT/('results/state_'+split+'_'+final['arm']+'.json'),check);assert check['adapter_state_sha256']==final['adapter_state_sha256'] and check['raw_frozen_state_sha256']==pre['raw_frozen_infer_sha256'] and check['canonical_exact_frozen_state_sha256']==lock['frozen_state_sha256'];checks.append(check)
 assert len(outputs)==60 and status['generation_calls_started']==status['generation_calls_completed']==60;dump(ROOT/'results/raw_predictions.json',{'records':outputs});status.update(state='evaluation_complete_pending_local_numeric_audit',finished_utc=utc(),terminal_checks=checks);dump(ROOT/'results/eval_status.json',status)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/eval_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'time':utc()});raise
''')
for f in (ROOT/'code').glob('*.py'):ast.parse(f.read_text(encoding='utf-8'))
print('created valid source files',len(list((ROOT/'code').glob('*.py'))))
