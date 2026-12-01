"""Supplementary scoring tolerance, prompted by the user's localization goal.

Same frozen predictions, score and NMS. No threshold fitting or primary-score
replacement. The center metric is not a standard box-IoU metric.
"""
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
from analyze_bottlenecks import read, save, table, boxes, iou, cardinality, metric

ROOT=Path(__file__).absolute().parent.parent
REPLAY=ROOT.parent/'几何回放迁移对照_20261019'


def main():
    rows=read(REPLAY/'results/oof_records.json')['records']
    out=[]
    for seed in (26,42,2026):
        rr=[r for r in rows if r['arm']=='geometry_replay' and r['seed']==seed]
        assert len(rr)==39 and sum(len(r['ground_truth_boxes_native']) for r in rr)==45
        for criterion in ('strict_iou_gt_0p5','relaxed_iou_gt_0p3','predicted_box_center_inside_gt'):
            tp=npred=0
            for r in rr:
                a=boxes(r['predictions_native']);g=np.asarray(r['ground_truth_boxes_native'])
                assert all(p['score']>=.3 for p in r['predictions_native'])
                if criterion=='predicted_box_center_inside_gt':
                    c=(a[:,:2]+a[:,2:])/2
                    mat=((c[:,None,:]>=g[None,:,:2]).all(-1)&(c[:,None,:]<=g[None,:,2:]).all(-1)).astype(float)
                    tp+=cardinality(mat)
                else:
                    tp+=cardinality(iou(a,g),.5 if criterion=='strict_iou_gt_0p5' else .3)
                npred+=len(a)
            out.append(dict(seed=seed,criterion=criterion,**metric(tp,npred)))
    table('results/localization_tolerance.csv',out)
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),
        user_goal='适度框大/框小可接受，重点是不错误定位；询问是否与阈值有关',
        scope='User-prompted supplementary post hoc diagnostics on historical39 positive images, not a newly validated performance target.',
        fixed_objectness_threshold=.3,fixed_nms_iou=.3,weights_or_predictions_changed=False,
        formal_primary_strict_iou=.5,primary_score_unchanged=True,
        metrics=out,mean_f1={c:float(np.mean([r['f1'] for r in out if r['criterion']==c])) for c in sorted({r['criterion'] for r in out})},
        score_threshold_effect='Filters whether to emit a proposal; does not directly resize its regressed width/height.',
        match_threshold_effect='Changes how existing proposals are counted as correct; does not improve model outputs.',
        center_metric_caveat='Maximum one-to-one matching by reconstructed clipped-box center inside provided GT; ignores box extent and is not interchangeable with IoU F1.',
        metric_choice='No relaxed criterion adopted as the main score. Its tolerance should follow the actual localization use case, not a desired numeric F1.',
        new_optimizer_updates=0,new_inference=0)
    save('results/localization_tolerance.json',result)
    print(json.dumps(result['mean_f1'],ensure_ascii=False))


if __name__=='__main__':main()
