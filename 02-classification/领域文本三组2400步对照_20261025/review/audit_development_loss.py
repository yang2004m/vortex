from pathlib import Path
import json,math,csv
from common import ROOT as R,sha,P,dump
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(s) for s in Path(p).read_text(encoding='utf-8').splitlines() if s.strip()]
def fixture():
 from development_loss import summarize
 rows=[{'loss':1.,'answer_len':2,'gt_count':1},{'loss':3.,'answer_len':4,'gt_count':2},{'loss':2.,'answer_len':2,'gt_count':0}]
 z={r['group']:r for r in summarize(rows)}
 assert z['all']['image_mean_loss']==2. and z['all']['token_mean_loss']==2.25
 assert z['single']['images']==z['multi']['images']==z['negative']['images']==1
 return {'state':'PASS','development_loss_image_token_weighting_checked':True}
def audit_development_loss():
 fixture()
 doc=rd(R/'results/development_loss.json');rows=doc['records'];journal=lines(R/'results/development_loss_journal.jsonl');started=[r for r in journal if r['event']=='started'];done=[r for r in journal if r['event']=='completed']
 expected={(a,t,r['id']) for a in P['arms'] for t in [1200,1800,2400] for r in rd(R/'data/eval_labels.json')['records']}
 assert len(rows)==len(started)==len(done)==len(expected)==414 and doc['forward_calls']==414 and doc['optimizer_updates']==doc['new_generations']==0
 assert len({(r['arm'],r['step'],r['id']) for r in rows})==414
 for rs in [rows,started,done]:assert {(r['arm'],r['step'],r['id']) for r in rs}==expected
 manifest=rd(R/'data/development_loss_input_manifest.json');refs={(r['arm'],r['id']):r for r in manifest['records']}
 lock=rd(R/'results/stages.lock.json');assert min(r['time'] for r in started)>=lock['time']
 ck={(z['arm'],z['step']):z['file_sha256'] for z in lock['stages']}
 for s in rd(R/'data/continuation_sources.json')['sources']:ck[(s['arm'],1200)]=s['sha256']
 doneby={(r['arm'],r['step'],r['id']):r for r in done}
 for r in rows:
  assert math.isfinite(r['loss']) and r['loss']>=0 and r['answer_len']>1 and r['optimizer_updates']==0
  ref=refs[(r['arm'],r['id'])]
  assert r['input_sha256']==ref['input_sha256'] and r['answer_len']==ref['answer_len'] and r['checkpoint_sha256']==ck[(r['arm'],r['step'])]
  for k,v in r.items():assert doneby[(r['arm'],r['step'],r['id'])][k]==v
 for z in doc['summary']:
  rr=[r for r in rows if r['arm']==z['arm'] and r['step']==z['step'] and (z['group']=='all' or z['group']=='single' and r['gt_count']==1 or z['group']=='multi' and r['gt_count']>=2 or z['group']=='negative' and r['gt_count']==0)]
  assert z['images']==len(rr)
  assert abs(z['image_mean_loss']-sum(r['loss'] for r in rr)/len(rr))<1e-12
  assert abs(z['token_mean_loss']-sum(r['loss']*r['answer_len'] for r in rr)/sum(r['answer_len'] for r in rr))<1e-12
 for a in P['arms']:
  for t in [1200,1800,2400]:
   z=rd(R/'results'/('development_loss_%s_%04d.json'%(a,t)))
   assert z['checkpoint_sha256']==ck[(a,t)] and not z['any_grad_present']
   assert z['frozen_numeric_sha256']==rd(R/'review/preflight.json')['frozen_numeric_sha256']
 for name,data in [('development_loss_curve.csv',doc['summary']),('development_loss_per_image.csv',rows)]:
  with (R/'results'/name).open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 dump(R/'review/development_loss_audit.json',{'state':'PASS','forward_calls':414,'optimizer_updates':0,'independently_recalculated_aggregates':True,'raw_logits_not_saved_no_claim_independent_CE_recompute':True,'all_source_checkpoints_input_and_lock_bound':True})

