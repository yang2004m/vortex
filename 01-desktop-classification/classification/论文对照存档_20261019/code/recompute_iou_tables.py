"""Standalone read-only recomputation from archived predictions; no model/GPU."""
from pathlib import Path
import json
import math
import sys
sys.dont_write_bytecode=True
import numpy as np

ROOT=Path(__file__).absolute().parent.parent
IOU_THRESHOLDS=(.1,.2,.3,.4,.5,.6,.7,.75,.8,.9)
SEEDS=(26,42,2026)


def as_boxes(pred):
    return np.asarray([[r[k] for k in ('x1','y1','x2','y2')] for r in pred],float).reshape(-1,4)


def iou(a,b):
    a=np.asarray(a,float).reshape(-1,4);b=np.asarray(b,float).reshape(-1,4)
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
    inter=wh.prod(-1)
    return inter/np.maximum(np.maximum(0,a[:,2:]-a[:,:2]).prod(-1)[:,None]+np.maximum(0,b[:,2:]-b[:,:2]).prod(-1)[None,:]-inter,1e-15)


def match(matrix,threshold=.5):
    # Maximize cardinality first, then summed IoU; no greedy duplicate counting.
    states={0:(0.,())}
    for pi,row in enumerate(matrix):
        nxt=dict(states)
        for mask,(total,pairs) in states.items():
            for gi,v in enumerate(row):
                if v>threshold and not mask&(1<<gi):
                    new=mask|(1<<gi);candidate=(total+float(v),pairs+((pi,gi),))
                    if new not in nxt or candidate[0]>nxt[new][0]:nxt[new]=candidate
        states=nxt
    best=max(states,key=lambda m:(m.bit_count(),states[m][0]))
    return states[best][1]


def metrics(tp,n,gt=45):
    return dict(tp=tp,fp=n-tp,fn=gt-tp,precision=tp/n if n else 0.,recall=tp/gt,f1=2*tp/(n+gt))


def center_matrix(a,g):
    c=(a[:,:2]+a[:,2:])/2
    return ((c[:,None,:]>=g[None,:,:2]).all(-1)&(c[:,None,:]<=g[None,:,2:]).all(-1)).astype(float)


def analyze(records):
    arms=sorted({r['arm'] for r in records})
    seed_metrics=[];means=[];geometry=[];candidate_diagnostics=[];matches=[]
    for arm in arms:
        for seed in SEEDS:
            rows=[r for r in records if r['arm']==arm and r['seed']==seed]
            assert len(rows)==39 and sum(len(r['ground_truth_boxes_native']) for r in rows)==45
            for threshold in IOU_THRESHOLDS:
                tp=n=0
                for r in rows:
                    a=as_boxes(r['predictions_native']);g=np.asarray(r['ground_truth_boxes_native'])
                    mat=iou(a,g);pairs=match(mat,threshold)
                    tp+=len(pairs);n+=len(a)
                    bypred=dict(pairs)
                    for pi in range(len(a)):
                        gi=bypred.get(pi)
                        matches.append(dict(arm=arm,seed=seed,id=r['id'],fold=r['fold'],strict_iou_threshold=threshold,
                            prediction_index=pi,is_true_positive=gi is not None,matched_gt_index=gi,
                            matched_iou=float(mat[pi,gi]) if gi is not None else None))
                seed_metrics.append(dict(arm=arm,seed=seed,strict_iou_threshold=threshold,
                    fixed_score_threshold=.3,fixed_nms_iou=.3,**metrics(tp,n)))
            raw_hits=official_hits=raw_n=official_n=0
            fn= {'no_raw_center_inside_gt':0,'raw_center_inside_gt_below_score_0p3':0,'NMS_or_matching':0}
            for r in rows:
                a=as_boxes(r['predictions_native']);g=np.asarray(r['ground_truth_boxes_native'])
                raw=r['top10_candidates_before_threshold_and_nms_native'];raw_a=as_boxes(raw)
                rm=center_matrix(raw_a,g);am=center_matrix(a,g)
                raw_hits+=len(match(rm));pairs=match(am);official_hits+=len(pairs)
                raw_n+=len(raw);official_n+=len(a)
                hit_gt={gi for _,gi in pairs}
                for gi in range(len(g)):
                    if gi in hit_gt:continue
                    jj=np.flatnonzero(rm[:,gi]>.5)
                    if not len(jj):fn['no_raw_center_inside_gt']+=1
                    elif max(raw[j]['score'] for j in jj)<.3:fn['raw_center_inside_gt_below_score_0p3']+=1
                    else:fn['NMS_or_matching']+=1
                mat=iou(a,g)
                for pi,box in enumerate(a):
                    gi=int(np.argmax(mat[pi]));target=g[gi]
                    wh=box[2:]-box[:2];gw=target[2:]-target[:2]
                    delta=((box[:2]+box[2:])-(target[:2]+target[2:]))/2/gw
                    geometry.append(dict(arm=arm,seed=seed,id=r['id'],fold=r['fold'],date_group=r['group_id'],
                        prediction_index=pi,score=r['predictions_native'][pi]['score'],best_iou_gt_index=gi,
                        best_iou=float(mat[pi,gi]),prediction_xyxy=box.tolist(),best_gt_xyxy=target.tolist(),
                        width_ratio=float(wh[0]/gw[0]),height_ratio=float(wh[1]/gw[1]),area_ratio=float(wh.prod()/gw.prod()),
                        center_dx_div_gt_width=float(delta[0]),center_dy_div_gt_height=float(delta[1]),
                        center_inside_best_gt=bool((abs(delta)<=.5).all()),
                        final_sha256=r['final_sha256'],source_sha256=r['source_sha256']))
            candidate_diagnostics.append(dict(arm=arm,seed=seed,
                official_center_metrics=metrics(official_hits,official_n),
                raw_top10_center_coverage=raw_hits/45,raw_top10_matched_gt=raw_hits,
                raw_top10_count=raw_n,raw_top10_matched_fraction=raw_hits/raw_n,
                center_miss_categories=fn,
                warning='Raw top10 coverage includes low scores and hundreds of unmatched proposals. This is not achieved detection recall or F1.'))
        for threshold in IOU_THRESHOLDS:
            rr=[m for m in seed_metrics if m['arm']==arm and m['strict_iou_threshold']==threshold]
            means.append(dict(arm=arm,strict_iou_threshold=threshold,
                mean_f1=float(np.mean([m['f1'] for m in rr])),
                mean_precision=float(np.mean([m['precision'] for m in rr])),
                mean_recall=float(np.mean([m['recall'] for m in rr]))))
    return dict(seed_iou_metrics=seed_metrics,mean_iou_metrics=means,
                prediction_geometry=geometry,per_prediction_iou_matches=matches,
                candidate_center_diagnostics=candidate_diagnostics)


def main():
    records=json.loads((ROOT/'snapshot/formal_results/oof_records.json').read_text('utf-8'))['records']
    actual=analyze(records)
    expected=json.loads((ROOT/'paper_tables/recomputed_results.json').read_text('utf-8'))
    assert actual==expected,'Archived output recomputation differs'
    print('PASS: standalone recomputation of both arms, 3 seeds, 10 IoUs, box geometry and candidate diagnostics.')


if __name__=='__main__':main()
