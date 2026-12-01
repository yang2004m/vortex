"""Descriptive, fixed-criterion missed-target comparison from audited OOF.

Raw-top10 coverage is a hindsight diagnostic, never deployable recall/F1.
No threshold, checkpoint, candidate, or training rule is selected here.
"""
import csv
import json
from collections import Counter
import numpy as np
import audit_results_v1 as a


def main():
    root = a.ROOT
    checked = a.read(root/'review/numeric_audit_v1.json')
    assert checked['status'] == 'PASS_LOCAL_NUMERIC_AUDIT'
    assert checked['summary']['sha256'] == a.sha(root/'results/summary.json')
    rows = a.read(root/'results/oof_records.json')['records']
    targets = []
    counts = {}
    for arm in a.ARMS:
        for seed in a.SEEDS:
            criteria = {'strict':Counter(), 'center':Counter()}
            for r in [r for r in rows if r['arm'] == arm and r['seed'] == seed]:
                truth = np.asarray(r['ground_truth_boxes_native'])
                official = r['predictions_native']
                raw = r['top10_candidates_before_threshold_and_nms_native']
                rb = a.boxes(raw)
                ov = a.overlaps(rb, truth)
                center = (rb[:,:2]+rb[:,2:])/2
                inside = (center[:,None,:] >= truth[None,:,:2]).all(-1) & (center[:,None,:] <= truth[None,:,2:]).all(-1)
                strict_hits = {gi for pi,gi in a.match(official,truth)['pairs']}
                center_hits = {gi for pi,gi in a.match(official,truth,center=True)['pairs']}
                for gi, gt in enumerate(truth):
                    strict_idx = np.flatnonzero(ov[:,gi] > .5)
                    center_idx = np.flatnonzero(inside[:,gi])
                    def category(hits, candidates, fallback):
                        if gi in hits:
                            return 'detected'
                        if len(candidates):
                            if max(raw[k]['score'] for k in candidates) < .3:
                                return 'compatible_raw_candidate_below_score_0.3'
                            return 'nms_or_one_to_one_competition'
                        return fallback
                    s = category(strict_hits, strict_idx,
                                 'raw_center_present_but_box_extent_or_shift_fails_iou' if len(center_idx) else 'no_raw_center_or_iou_match')
                    c = category(center_hits, center_idx, 'no_raw_center_match')
                    criteria['strict'][s] += 1;criteria['center'][c] += 1
                    targets.append(dict(arm=arm,seed=seed,id=r['id'],fold=r['fold'],gt_index=gi,
                                        x1=gt[0],y1=gt[1],x2=gt[2],y2=gt[3],
                                        width_at224=(gt[2]-gt[0])*224/r['width'],height_at224=(gt[3]-gt[1])*224/r['height'],
                                        strict_detected=int(gi in strict_hits),center_detected=int(gi in center_hits),
                                        strict_miss_description=s,center_miss_description=c,
                                        raw_any_center_match=int(bool(len(center_idx))),
                                        raw_best_iou=float(ov[:,gi].max()) if len(raw) else None,
                                        raw_best_center_score=max(raw[k]['score'] for k in center_idx) if len(center_idx) else None))
            counts[f'{arm}/seed{seed}'] = {k:dict(v) for k,v in criteria.items()}
            assert sum(criteria['strict'].values()) == sum(criteria['center'].values()) == 45
    assert len(targets) == 270
    persistent = {}
    for arm in a.ARMS:
        group = {}
        for r in targets:
            if r['arm'] == arm:
                group.setdefault((r['id'],r['gt_index']),[]).append(r)
        assert len(group) == 45 and all(len(v)==3 for v in group.values())
        persistent[arm] = dict(strict_all3_missed=sum(all(not r['strict_detected'] for r in v) for v in group.values()),
                               center_all3_missed=sum(all(not r['center_detected'] for r in v) for v in group.values()),
                               strict_all3_detected=sum(all(r['strict_detected'] for r in v) for v in group.values()),
                               raw_center_coverage_mean=float(np.mean([r['raw_any_center_match'] for v in group.values() for r in v])))
    out = root/'review/missed_gt_comparison_v1.csv'
    assert not out.exists()
    with out.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(targets[0]));writer.writeheader();writer.writerows(targets)
    result = dict(status='LOCAL_DESCRIPTIVE_DIAGNOSTIC',training_binding_sha256=a.EXPECTED_BINDING,
                  score=.3,nms=.3,strict_iou=.5,counts=counts,persistent=persistent,
                  source=a.entry(root/'results/oof_records.json'),per_GT_csv=a.entry(out),
                  warning='270 GT presentations are45providedboxes repeated across2arms/3seeds, not270independenttargets. Rawcoverage uses GT hindsight; not deployable recall or F1.',
                  interpretation='Descriptions use edge existence, while official counts use one-to-one matching. Not expert verification of object identity or true real-negative errors.',
                  optimizer_calls=0,model_inferences=0)
    a.write_json(root/'review/miss_analysis_v1.json',result)
    print(json.dumps(dict(persistent=persistent),ensure_ascii=False),flush=True)


if __name__ == '__main__':main()
