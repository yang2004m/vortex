"""Descriptive error categories at the frozen threshold; no tuning or training."""
from pathlib import Path
import json
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
import replay_experiment as x
sys.path.insert(0,str(ROOT/'review'))
from verify_results_v2 import overlaps,box
import numpy as np


def main():
    rows=x.read(ROOT/'results/oof_records.json')['records']
    detailed=[];summaries=[]
    for r in rows:
        candidates=r['top10_candidates_before_threshold_and_nms_native']
        for g in r['fn_gt_indices']:
            truth=r['ground_truth_boxes_native'][g]
            good=[p for p in candidates if overlaps(box(p),truth)>.5]
            if not good:category='top10_has_no_box_with_IoU_gt_0.5'
            elif max(p['score'] for p in good)<.3:category='overlapping_candidate_below_fixed_score_0.3'
            else:category='NMS_or_one_to_one_competition'
            detailed.append(dict(arm=r['arm'],seed=r['seed'],fold=r['fold'],id=r['id'],gt_index=g,category=category,
                                 max_top10_iou=max([overlaps(box(p),truth) for p in candidates],default=0.),
                                 maximum_score_of_IoU_gt_0_5_candidates=max([p['score'] for p in good],default=None),
                                 native_gt=json.dumps(truth),final_sha256=r['final_sha256']))
    for arm in ('ordinary_control_reused','geometry_replay'):
        for seed in x.SEEDS:
            subset=[r for r in detailed if r['arm']==arm and r['seed']==seed]
            categories={key:sum(r['category']==key for r in subset) for key in ('top10_has_no_box_with_IoU_gt_0.5','overlapping_candidate_below_fixed_score_0.3','NMS_or_one_to_one_competition')}
            assert len(subset)==sum(r['fn'] for r in rows if r['arm']==arm and r['seed']==seed)
            summaries.append(dict(arm=arm,seed=seed,total_fn=len(subset),**categories))
    if detailed:x.write_csv(ROOT/'reports/fn_case_source.csv',list(detailed[0]),detailed)
    x.write_csv(ROOT/'reports/fn_categories.csv',list(summaries[0]),summaries)
    sizes=[]
    for r in x.records():
        for g,b in enumerate(r['boxes']):
            w=(b[2]-b[0])*224/r['width'];h=(b[3]-b[1])*224/r['height']
            sizes.append(dict(id=r['id'],gt_index=g,width_input224=w,height_input224=h,width_output_cells=w/4,height_output_cells=h/4))
    x.write_csv(ROOT/'reports/gt_size_source.csv',list(sizes[0]),sizes)
    eda={k:dict(minimum=float(np.min([r[k] for r in sizes])),median=float(np.median([r[k] for r in sizes])),maximum=float(np.max([r[k] for r in sizes]))) for k in ('width_input224','height_input224','width_output_cells','height_output_cells')}
    x.atomic_json(ROOT/'review/error_diagnostics.json',dict(status='complete_descriptive_only',threshold_unchanged=.3,score_or_NMS_tuning_performed=False,
                  per_seed=summaries,gt_size_eda=eda,source_sha256=x.sha256(__file__),scope='Post-training descriptive categories on the same historical OOF; not independent evidence or a cause attribution.'))
    print(json.dumps(dict(per_seed=summaries,gt_size_eda=eda),ensure_ascii=False))


if __name__=='__main__':main()
