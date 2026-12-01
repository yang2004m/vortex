"""Shared fold-safe ranking, calibration and localization-based model selection."""
import numpy as np
import pandas as pd
from data.candidates import nms
from evaluation.metrics import iou,select_threshold_f1


def evaluate(images,candidates,score_maps,gt,threshold=None,pool=None,nms_iou=.3):
    records=[]
    for iid in images:
        rows=candidates.rows(iid) if pool is None else np.asarray(pool[iid],int)
        if len(rows)==0:raise ValueError('Missing evaluation candidates: '+iid)
        scores=np.array([score_maps[iid][int(r)] for r in rows],float)
        if not np.isfinite(scores).all():raise ValueError('Missing/nonfinite scores')
        boxes=candidates.idx.iloc[rows][['xmin','ymin','xmax','ymax']].to_numpy(float)
        keep=nms(boxes,scores,nms_iou)[:5]
        top=float(scores[keep[0]])
        record=dict(image_id=iid,is_positive=int(iid in gt),top1_score=top,
                    predicted_positive=bool(threshold is not None and top>=threshold),
                    selected_candidate_rows='|'.join(str(int(rows[j])) for j in keep),
                    selected_boxes=boxes[keep].tolist(),selected_scores=scores[keep].tolist())
        if iid in gt:
            overlaps=[max(iou(boxes[j],g) for g in gt[iid]) for j in keep]
            best=max(overlaps,default=0)
            record.update(best_iou=best,**{'hit@.5':int(best>=.5),'hit@.75':int(best>=.75),'hit1@.5':int(overlaps[0]>=.5)})
        else:record.update(best_iou=np.nan,**{'hit@.5':0,'hit@.75':0,'hit1@.5':0})
        records.append(record)
    return pd.DataFrame(records)


def localisation_objective(frame):
    pos=frame[frame.is_positive==1]
    if pos.empty:raise ValueError('No positive validation images')
    return float(pos['hit@.5'].mean()),float(pos.best_iou.mean())


def choose_lambda(grid,evaluate_validation):
    """Never compare a classifier score to an IoU threshold."""
    best=None
    for lam in sorted(set(map(float,grid))):
        frame=evaluate_validation(lam)
        objective=localisation_objective(frame)
        if best is None or objective>best[0]:
            ps=frame.loc[frame.is_positive==1,'top1_score'].tolist()
            ns=frame.loc[frame.is_positive==0,'top1_score'].tolist()
            if not ns:raise ValueError('No negative validation images for FPR threshold')
            best=(objective,lam,select_threshold_f1(ps,ns))
    return best[1],best[2],best[0]


def summarize(frame):
    pos=frame[frame.is_positive==1];neg=frame[frame.is_positive==0]
    return dict(n_pos=len(pos),n_neg=len(neg),**{'recall@5_iou0.5':float(pos['hit@.5'].mean()),
        'recall@1_iou0.5':float(pos['hit1@.5'].mean()),'recall@5_iou0.75':float(pos['hit@.75'].mean()),
        'mean_best_iou@5':float(pos.best_iou.mean()),'fpr':float(neg.predicted_positive.mean()) if len(neg) else np.nan})
