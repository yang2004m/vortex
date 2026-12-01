"""Localization F1 on complete procedural references, continuous xyxy, one-to-one matching."""
import numpy as np
from scipy.optimize import linear_sum_assignment

def iou_matrix(pred,gt):
    p=np.asarray(pred,dtype=np.float64).reshape(-1,4)
    g=np.asarray(gt,dtype=np.float64).reshape(-1,4)
    if not len(p) or not len(g):
        return np.zeros((len(p),len(g)))
    assert np.isfinite(p).all() and np.isfinite(g).all()
    assert (p[:,2:]>=p[:,:2]).all() and (g[:,2:]>=g[:,:2]).all()
    lo=np.maximum(p[:,None,:2],g[None,:,:2])
    hi=np.minimum(p[:,None,2:],g[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(-1)
    union=(p[:,2:]-p[:,:2]).prod(-1)[:,None]+(g[:,2:]-g[:,:2]).prod(-1)[None,:]-inter
    return inter/np.maximum(union,1e-12)

def counts(pred,gt,threshold=.5):
    iou=iou_matrix(pred,gt)
    if not iou.size:
        return 0,len(pred),len(gt)
    # Cardinality dominates IoU, so a valid second match cannot be lost to a single high-IoU pair.
    valid=iou>=threshold
    weight=valid*(min(iou.shape)+1)+iou*valid
    rows,cols=linear_sum_assignment(-weight)
    tp=int(valid[rows,cols].sum())
    return tp,len(pred)-tp,len(gt)-tp

def summarize(tp,fp,fn):
    precision=tp/(tp+fp) if tp+fp else 0.
    recall=tp/(tp+fn) if tp+fn else 0.
    f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    return {'tp':int(tp),'fp':int(fp),'fn':int(fn),'precision':precision,'recall':recall,'f1':f1}

def evaluate(records,score_threshold=.5,iou_threshold=.5):
    sums=np.zeros(3,dtype=int)
    groups={}
    for r in records:
        pred=[p['xyxy'] for p in r['predictions'] if p['score']>=score_threshold]
        c=np.array(counts(pred,r['ground_truth'],iou_threshold))
        sums+=c
        for key in [f"family:{r['family']}",f"difficulty:{r['difficulty']}",f"brightness:{r['brightness']}",f"target_present:{bool(r['ground_truth'])}"]:
            groups[key]=groups.get(key,np.zeros(3,dtype=int))+c
    return {**summarize(*sums),'score_threshold':score_threshold,'iou_threshold':iou_threshold,
        'images':len(records),'by_group':{k:summarize(*v) for k,v in groups.items()},
        'metric_type':'instance localization F1, continuous original-coordinate boxes; not classification F1'}

def select_threshold(records,candidates,iou=.5):
    values=[evaluate(records,t,iou) for t in candidates]
    return max(values,key=lambda v:(v['f1'],v['score_threshold']))
