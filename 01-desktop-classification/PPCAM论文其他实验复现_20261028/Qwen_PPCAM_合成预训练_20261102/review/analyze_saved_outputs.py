"""Posthoc CPU diagnosis only; no model forward, no fit, no retuning or overwrite."""
from pathlib import Path
from datetime import datetime
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from common import ROOT,read,write,sha,utc
from metrics import evaluate,map_boxes,matching,iou
run=Path(read(ROOT/'latest_run.json')['run'])
assert read(run/'supervisor_exit.json')['exit_code']==0 and read(run/'train_wrapper_exit.json')['exit_code']==0
out=run/'review'/datetime.now().strftime('posthoc_%Y%m%d_%H%M%S_%f');out.mkdir(exist_ok=False)
source=[r for r in read(ROOT/'data/reuse_01/synthetic.json')['rows'] if r['split']=='test']
known=read(ROOT/'data/reuse_01/real.json')['known_box_development']
yy,xx=np.mgrid[:14,:14];valid=((xx-6.5)**2+(yy-6.5)**2<6.9**2).ravel()
result=[];bindings={}
def load(p):bindings[str(p)]=sha(p);return np.load(p,allow_pickle=False)
def known_diagnosis(raw,threshold=.5):
    targets=sum(len(r['boxes']) for r in known);count=0;predictions=0;best_iou=[];registered_negative_outputs=0
    for r,a in zip(known,raw['R']):
        pp=[b['xyxy'] for b in map_boxes(a,threshold)];gt=r['boxes'];count+=matching(pp,gt);predictions+=len(pp)
        if not r['label']:registered_negative_outputs+=len(pp)
        if gt:best_iou.extend(iou(pp,gt).max(0).tolist() if pp else [0.]*len(gt))
    return {'known_matches':count,'known_targets':targets,'known_recall':count/targets,'total_predictions':predictions,
        'outputs_on_registered_negative_images':registered_negative_outputs,'mean_best_iou':float(np.mean(best_iou)),
        'threshold':threshold,'precision':None,'f1':None,'reason':'known potentially incomplete development boxes'}
for arm in ['B','H','S','SP']:
    path=run/arm;before=load(path/'real_before_adaptation_raw.npz');after=load(path/'selected_real_known_development_raw.npz')
    before_fixed=known_diagnosis(before);after_fixed=known_diagnosis(after)
    s=after['S'].reshape(len(known),-1)[:,valid];p=after['P'].reshape(len(known),-1)[:,valid];r=after['R'].reshape(len(known),-1)[:,valid]
    pos=np.array([k['label']==1 for k in known]);active=p>.5
    saturation={'S_gt0_95_fraction_positive_images':float((s[pos]>.95).mean()),
        'S_gt0_95_fraction_registered_negative_images':float((s[~pos]>.95).mean()),
        'mean_S_on_low_pattern_positions':float(s[p<.1].mean()),'mean_abs_R_minus_P':float(np.abs(r-p).mean()),
        'mean_R_over_P_on_active_pattern':float((r[active]/p[active]).mean()) if active.any() else None}
    sb=load(path/'source_selected_test_raw.npz');sa=load(path/'selected_synthetic_test_raw.npz')
    rec={'arm':arm,'real_before_fixed0_5':before_fixed,'real_after_fixed0_5':after_fixed,
        'source_before_fixed0_5':evaluate(sb['R'],source,.5),'source_after_fixed0_5':evaluate(sa['R'],source,.5),
        'semantic_diagnostics':saturation}
    result.append(rec);print(json.dumps(rec,ensure_ascii=False),flush=True)
viewed=['B_000.png','H_000.png','S_000.png','SP_000.png','H_001.png','H_005.png','H_010.png','H_015.png','S_005.png','SP_010.png','curves_color.png','curves_gray.png']
write(out/'analysis.json',{'utc':utc(),'status':'CPU_POSTHOC_DIAGNOSIS','results':result,'input_sha256':bindings,
    'new_model_forwards':0,'new_optimization':0,'no_threshold_or_model_selection_changed':True})
write(out/'technical_visual_observations.json',{'utc':utc(),'scope':'actual assistant viewed10four-panel sheets and color/gray curves; not all142 semantic review',
    'viewed_files_sha256':{n:sha(run/'review'/n) for n in viewed},
    'observations':['Case000 all4arms focus near existing annotated fold rather than the brightest lower ribbon; boxes larger than known annotation',
        'H001 predicted box shifted downward and enlarged relative to cyan annotation',
        'H005/S005 shape response concentrates near annotated return fold; semantic response spatially broad',
        'H010/SP010 two known boxes receive one encompassing output; whole-image brightest edge is not the only activated location',
        'H015 registered negative image has a prediction on an intense auroral band',
        'Source fixed0.5 validation F1 falls with later source passes; real validation BCE rises late especially S/SP'],
    'no_physical_target_correctness_acceptance':True,'new_model_forwards':0,'new_optimization':0})
print('OUTPUT '+str(out),flush=True)
