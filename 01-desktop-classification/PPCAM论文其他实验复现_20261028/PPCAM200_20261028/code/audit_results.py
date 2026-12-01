"""CPU integrity audit after durable worker process exit; no optimizer/forward."""
import csv,json,traceback
from collections import defaultdict
import numpy as np
import torch
from common import ROOT,read_json,read_csv,sha,write_json,verify_binding,now
from model_adapter import normalize_resize_and_boxes
def main():
 binding=verify_binding();assert read_json(ROOT/'review/worker_exit.json')['exit_code']==0;assert read_json(ROOT/'review/worker_process_exit.json')['exit_code']==0
 starts={};completes={};epochs=[];export_cases=[]
 with (ROOT/'results/events.jsonl').open(encoding='utf-8') as f:
  for line in f:
   r=json.loads(line);key=(r.get('epoch'),r.get('batch'))
   if r['event']=='batch_start':assert key not in starts;starts[key]=r
   if r['event']=='batch_complete':assert key not in completes;completes[key]=r
   if r['event']=='epoch_complete':epochs.append(r)
   if r['event']=='localization_export_case':export_cases.append(r)
 expected={(e,b) for e in range(1,201) for b in range(1,685)};assert set(starts)==set(completes)==expected
 assert len(epochs)==200 and len(export_cases)==117
 plan=np.load(ROOT/'data/paired_indices_first100.npy');train=read_csv(ROOT/'data/train_5475.csv')
 for e in range(1,201):
  for b in range(1,685):assert starts[(e,b)]['source_ids']==[train[i]['source_id'] for i in plan[(e-1)%100,b-1]]
 updates=sum(r['updated'] for r in completes.values());skips=len(completes)-updates;assert skips<=512
 curve=read_csv(ROOT/'results/learning_curve.csv');assert len(curve)==200
 val=defaultdict(list)
 with (ROOT/'results/validation_predictions.jsonl').open(encoding='utf-8') as f:
  for line in f:r=json.loads(line);val[r['epoch']].append(r)
 val_ids=[r['source_id'] for r in read_csv(ROOT/'data/validation_edited603.csv')];weights=np.array([5475/(2*2382),5475/(2*3093)])
 for epoch in range(1,201):
  rs=val[epoch];assert len(rs)==603 and [r['source_id'] for r in rs]==val_ids
  logits=np.array([r['logits'] for r in rs]);labels=np.array([r['label'] for r in rs]);assert np.isfinite(logits).all()
  centered=logits-logits.max(1,keepdims=True);ce=np.log(np.exp(centered).sum(1))-centered[np.arange(603),labels]
  assert np.max(np.abs(ce-np.array([r['CE_unweighted'] for r in rs])))<5e-5
  accuracy=float((logits.argmax(1)==labels).mean());assert abs(accuracy-float(curve[epoch-1]['validation_accuracy']))<1e-12
  weighted=float((ce*weights[labels]).sum()/weights[labels].sum());assert abs(weighted-float(curve[epoch-1]['validation_global_weighted_CE']))<5e-5
 locks=read_json(ROOT/'review/checkpoint_lock.json')['checkpoints'];locks['epoch100']=read_json(ROOT/'review/epoch100_lock.json');checks=[]
 for tag,info in locks.items():
  file=ROOT/info['file'];assert sha(file)==info['sha256'];state=torch.load(file,map_location='cpu',weights_only=False)
  assert len(state['model'])==152 and state['protocol_sha256']==sha(ROOT/'protocol.json')
  assert all(torch.isfinite(v).all() for v in state['model'].values())
  assert {int(v['step'].item()) for v in state['optimizer']['state'].values()}=={state['actual_optimizer_updates']}
  for k in ['scaler','scheduler','rng_python','rng_numpy','rng_torch','rng_cuda']:assert k in state
  assert state['scheduler']['T_max']==200
  if tag=='final':assert state['epoch_completed']==200 and state['attempts']==136800 and state['actual_optimizer_updates']==updates
  if tag=='epoch100':assert state['epoch_completed']==100 and state['attempts']==68400
  checks.append({'tag':tag,'epoch':state['epoch_completed'],'updates':state['actual_optimizer_updates'],'SHA256':info['sha256']});del state
 for tag in ['epoch100','final','best']:
  rows=read_json(ROOT/f'results/maps_{tag}/predictions.json');assert len(rows)==39
  for r in rows:
   assert sha(r['image_path'])==r['image_sha256']
   a=np.load(ROOT/f"results/maps_{tag}/{r['source_id']}.npz")
   assert np.allclose(a['D'],a['S1_signed']-a['S0_signed'],rtol=1e-6,atol=1e-8)
   assert np.allclose(a['M3_PPCAM'],a['M2_PSA']*np.maximum(a['S1_signed'],0),rtol=1e-6,atol=1e-8)
   expected_soft=a['M2_PSA']*(.5+.5/(1+np.exp(-np.clip(a['D'],-80,80))))
   assert np.allclose(a['C4_soft_contrast'],expected_soft,rtol=2e-6,atol=1e-7)
   for key,item in r['maps'].items():
    _,boxes=normalize_resize_and_boxes(a[key],r['width'],r['height']);assert boxes==item['boxes_xyxy']
 summary=read_json(ROOT/'results/summary.json');assert summary['epochs']==200
 with (ROOT/'results/final_training_predictions.jsonl').open(encoding='utf-8') as f:fitting=[json.loads(x) for x in f]
 assert len(fitting)==5475 and all(r['epoch']==200 for r in fitting)
 write_json(ROOT/'review/integrity_audit.json',{'status':'PASS','time':now(),'scope':'same-author local CPU integrity, not independent accuracy review','epochs':200,'starts':len(starts),'completions':len(completes),'updates':updates,'AMP_skips':skips,'classification_validation_predictions':sum(map(len,val.values())),'training_final_predictions':len(fitting),'map_exports':117,'checkpoint_checks':checks,'binding_files':len(binding['files']),'new_forward_or_optimizer_updates':0,'full_GT_F1_available':False})
 print('AUDIT_PASS',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException:
  write_json(ROOT/'review/integrity_audit_failure.json',{'time':now(),'traceback':traceback.format_exc()});raise
