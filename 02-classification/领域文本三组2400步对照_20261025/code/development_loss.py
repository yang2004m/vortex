from common import *
import shutil
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def summarize(rows):
 assert rows
 out=[]
 for group,test in [('all',lambda n:True),('single',lambda n:n==1),('multi',lambda n:n>=2),('negative',lambda n:n==0)]:
  rr=[r for r in rows if test(r['gt_count'])]
  out.append({'group':group,'images':len(rr),'image_mean_loss':sum(r['loss'] for r in rr)/len(rr) if rr else None,'token_mean_loss':sum(r['loss']*r['answer_len'] for r in rr)/sum(r['answer_len'] for r in rr) if rr else None})
 return out
def build_input_manifest(proc):
 labels=read(ROOT/'data/eval_labels.json')['records'];train=read(ROOT/'data/train.json')['records']
 assert len(labels)==46 and len(train)==275
 assert {r['sha256'] for r in labels}.isdisjoint(r['sha256'] for r in train)
 rows=[]
 for arm in P['arms']:
  ph=select_arm(arm)
  for r in sorted(labels,key=lambda x:x['id']):
   e=prepare_record(proc,r,True)
   rows.append({'arm':arm,'id':r['id'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'target':e['target'],'answer_len':e['answer_len'],'prompt_sha256':ph,'pixel_sha256':tensor_sha(e['inputs']['pixel_values'])})
 out={'records':rows,'label_file_sha256':sha(ROOT/'data/eval_labels.json'),'scope':'Teacher-forced development measurements only; no real optimizer update','real_optimizer_updates':0}
 assert len(rows)==138
 dump(ROOT/'data/development_loss_input_manifest.json',out)
 return out
def evaluate_development_loss(model,proc,locked,sources,base_numeric):
 assert (ROOT/'results/stages.lock.json').exists()
 assert len(locked)==6 and not (ROOT/'results/development_loss_journal.jsonl').exists()
 manifest=read(ROOT/'data/development_loss_input_manifest.json');assert manifest['label_file_sha256']==sha(ROOT/'data/eval_labels.json')
 refs={(r['arm'],r['id']):r for r in manifest['records']};labels=read(ROOT/'data/eval_labels.json')['records']
 states=[{'arm':s['arm'],'step':1200,'path':s['path'],'file_sha256':s['sha256'],'adapter_state_sha256':s['adapter_state_sha256']} for s in sources]+locked
 assert len(states)==9
 ledger=ROOT/'results/development_loss_journal.jsonl';allrows=[];summaries=[];model.zero_grad(set_to_none=True);model.eval()
 for cp in states:
  arm=cp['arm'];step=cp['step'];select_arm(arm)
  assert sha(cp['path'])==cp['file_sha256']
  ck=torch.load(cp['path'],map_location='cpu',weights_only=False);load_trainable(model,ck['adapter']);del ck
  assert state_sha(trainable(model))==cp['adapter_state_sha256']
  assert not any(p.grad is not None for p in model.parameters())
  rows=[]
  for r in sorted(labels,key=lambda x:x['id']):
   assert time.time()-read(ROOT/'launch.json')['initial_started_unix']<P['budget']['wall_seconds_max']
   assert shutil.disk_usage(ROOT).free>=20*2**30
   e=prepare_record(proc,r,True);ref=refs[(arm,r['id'])]
   assert e['input_sha256']==ref['input_sha256'] and e['target']==ref['target'] and e['answer_len']==ref['answer_len']
   n=e['answer_len'];inp={k:v.cuda() for k,v in e['inputs'].items()}
   append_ledger(ledger,{'event':'started','arm':arm,'step':step,'id':r['id'],'input_sha256':e['input_sha256'],'checkpoint_sha256':cp['file_sha256'],'time':utc()})
   with torch.inference_mode(),torch.autocast('cuda',dtype=torch.float16):
    out=model(**inp,use_cache=False,logits_to_keep=n+1,return_dict=True)
    y=inp['input_ids'][:,-n:];assert out.logits.shape[1]==n+1
    ce=torch.nn.functional.cross_entropy(out.logits[:,:-1,:].float().reshape(-1,out.logits.shape[-1]),y.reshape(-1))
   value=float(ce);assert math.isfinite(value)
   row={'arm':arm,'step':step,'id':r['id'],'filename':r['filename'],'gt_count':len(r['boxes']),'loss':value,'answer_len':n,'input_sha256':e['input_sha256'],'checkpoint_sha256':cp['file_sha256'],'optimizer_updates':0}
   append_ledger(ledger,{'event':'completed',**row,'time':utc()});rows.append(row);allrows.append(row)
   del inp,out,y,ce,e
  assert len(rows)==46 and state_sha(trainable(model))==cp['adapter_state_sha256']
  assert frozen_value_sha(model)==base_numeric and not any(p.grad is not None for p in model.parameters())
  sums=[{'arm':arm,'step':step,**z} for z in summarize(rows)];summaries.extend(sums)
  dump(ROOT/'results'/('development_loss_%s_%04d.json'%(arm,step)),{'records':rows,'summary':sums,'checkpoint_sha256':cp['file_sha256'],'any_grad_present':False,'frozen_numeric_sha256':base_numeric})
  print(json.dumps({'event':'development_loss_complete','arm':arm,'step':step,'images':46,'loss':sums[0]['image_mean_loss']}),flush=True)
 assert len(allrows)==414
 dump(ROOT/'results/development_loss.json',{'records':allrows,'summary':summaries,'forward_calls':414,'new_generations':0,'optimizer_updates':0,'meaning':'Answer-token teacher-forced loss on consumed development labels; not direct IoU'})

