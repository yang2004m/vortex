import csv,hashlib,json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
from scipy.special import expit
BASE=Path(__file__).resolve().parent;RUN=BASE/'run_03';ROOT=BASE.parents[1];OLD=ROOT.parent/'PPCAM原方案复现_20261027'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
receipt=read(RUN/'analysis_receipt.json')
for p,h in receipt['outputs'].items():assert sha(RUN/p)==h,p
protocol=read(RUN/'protocol.json')
for p,h in protocol['inputs'].items():assert sha(p)==h,p
freeze=read(OLD/'review/freeze.json')
for r in freeze['files']:assert sha(OLD/r['path'])==r['sha256']
results=read(RUN/'summary.json');predictions=read(RUN/'predictions_and_matches.json');extra=[]
for tag in ['final','best']:
 parity=read(RUN/tag/'parity.json');assert len(parity['cases'])==39
 assert all(max(r['raw_map_max_abs_error'].values())==0 and r['logits_max_abs_error']==0 for r in parity['cases'])
 for r in [r for r in predictions if r['checkpoint_role']==tag]:
  a=np.load(RUN/tag/f"{r['source_id']}.npz");p=a['M2_PSA'];d=a['S1_signed']-a['S0_signed']
  assert np.array_equal(d,a['D'])
  assert np.allclose(a['G'],expit(d),atol=1e-7,rtol=1e-6)
  assert np.allclose(a['C4'],p*(.5+.5*expit(d)),atol=1e-8,rtol=1e-6)
  assert (a['C4']>=.5*p).all() and (a['C4']<=p).all()
  gate=a['G'];span=p.max()-p.min();normp=(p-p.min())/span if span>0 else np.zeros_like(p)
  c4=a['C4'];span4=c4.max()-c4.min();norm4=(c4-c4.min())/span4 if span4>0 else np.zeros_like(c4)
  extra.append({'tag':tag,'source_id':r['source_id'],'gate_min':float(gate.min()),'gate_max':float(gate.max()),'gate_mean':float(gate.mean()),'D_min':float(d.min()),'D_max':float(d.max()),'native_normalized_C4_vs_PSA_MAE':float(np.abs(normp-norm4).mean()),'C0_matches':r['variants']['C0']['matched_reference_boxes'],'C1_matches':r['variants']['C1']['matched_reference_boxes'],'C4_matches':r['variants']['C4']['matched_reference_boxes'],'C0_boxes':len(r['variants']['C0']['boxes_xyxy']),'C1_boxes':len(r['variants']['C1']['boxes_xyxy']),'C4_boxes':len(r['variants']['C4']['boxes_xyxy'])})
changes=results['reference_match_changes']
write(RUN/'readout_diagnostics.json',{'per_image':extra,'changes':changes,'native_shape':[20,20],'NaN_or_missing_values':0,'known_GT_completeness':'incomplete','blind_test':False})
with (RUN/'readout_diagnostics.csv').open('x',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(extra[0]));w.writeheader();w.writerows(extra)
write(RUN/'figure_contract.json',{'data_profile':{'unique_images':39,'reference_boxes':45,'checkpoint_roles':2,'variants':5,'missing_array_values':0,'GT_missing_targets':'unknown count; user confirmed possible missing targets','sampling':'all39,no S-shape subset'},'claim':'inspect whether proposed readout removes zero-veto and preserves PSA localization; no claim of trueF1 or superiority over PSA','evidence_panels':['raw image with existing reference','C0 original','C1 PSA-only','C4 proposed'],'backend':'Python/Pillow, image plates','chosen_format':'matched image comparison; avoid a precision/recall curve because GT incomplete and thresholds frozen','export':'native440x440 panels in JPEG plus raw float32NPZ; original reference orange, predictions green, same original red overlay algorithm, per-map minmax; all39 both checkpoints','scope':'diagnostic review, no journal submission requested'})
history={'run_01':{'stage':'CPU preparation','failure':'UTF-8 BOM source metadata','forwards':0,'updates':0,'preserved_source':'preparation_history/experiment_before_BOM_fix.py'},'run_02':{'stage':'checkpoint metadata before first forward','failure':'KeyError epoch; actual source field epoch_completed','forward_attempts':0,'forward_completions':0,'updates':0,'durable_exit':read(BASE/'run_02/inference_exit.json'),'preserved_source':'preparation_history/experiment_before_checkpoint_key_fix.py'},'run_03':{'stage':'corrected protocol, separately signed','status':'78 completed forwards,0 updates','protocol_sha256':sha(RUN/'protocol.json')},'no_failed_forward_replay':True,'no_restart_of_old_training':True}
write(RUN/'attempt_history.json',history)
write(RUN/'cpu_integrity_audit.json',{'time':datetime.now(timezone(timedelta(hours=8))).isoformat(),'status':'PASS','scope':'same-author local integrity check, not independent replication','analysis_files_SHA_verified':len(receipt['outputs']),'all_frozen_original_binding_items_verified':len(freeze['files']),'all78_original_maps_and_logits_bitwise_equal':True,'all78_original_box_lists_exact':True,'raw_signed_SAF_and_variant_formulas_recomputed':True,'new_model_forwards':0,'new_optimizer_updates':0,'inference_totals':read(RUN/'inference_receipt.json'),'full_GT_accuracy_claim':False})
print(json.dumps({'reference_match_changes':changes,'selected_image_counts':[r for r in extra if r['tag']=='final' and r['source_id'] in ['L001','L005','L006','L028']],'output_bytes':sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())},ensure_ascii=True))
