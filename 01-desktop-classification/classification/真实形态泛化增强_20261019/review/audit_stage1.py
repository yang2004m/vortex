"""Post-exit same-author audit with an alternate matching implementation.

No CUDA calls or optimizer. Checks all parameters/coordinates; materialized
augmentation pixels are sampled at1/200/400/600 perrun, explicitly not all21600.
"""
import sys,json,math
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
from study import *
sys.path.insert(0,str(PARENT/'review'))
import audit_results_v1 as a
from augmentation import parameters,acceptable,transformed_boxes,batch


def transaction(path):
    v=read(path);assert digest(v['payload'])==v['payload_sha256'],str(path)
    return v['payload']


def audit():
    exit_receipt=read(ROOT/'results/launcher_exit.json');assert exit_receipt['exit_code']==0
    binding=verify_binding();summary=read(ROOT/'results/summary.json')
    assert summary['binding_sha256']==binding and summary['formal_logical_updates']==5400
    locks=transaction(ROOT/'results/all_finals_lock.json');assert locks['binding_sha256']==binding and locks['all9_locked_before_heldout']
    assert len(locks['finals'])==9
    torch.set_num_threads(4);legacy={r['id']:r for r in records()};controls=read(ROOT/'data/control_references.json')
    model=base.new_model(torch.device('cpu'));initial=base.model_state_hash(model);encoder=base.model_state_hash(model.encoder)
    historychecks=[];pixelchecks=[];total=0;plan_presentations=0
    for final in locks['finals']:
        fold,seed=final['fold'],final['seed'];verify(final)
        directory=Path(final['path']).parent;index=base.engine.verify_checkpoint_index(directory)
        assert [x['step'] for x in index['checkpoints']]==[200,400,600]
        assert final['sha256']==index['final']['sha256']==index['checkpoints'][-1]['sha256']
        saved=torch.load(final['path'],map_location='cpu',weights_only=False)
        assert saved['protocol']==cfg() and saved['completed_optimizer_steps']==600 and saved['source_sha256']==base.SOURCE_SHA
        assert saved['binding_sha256']==binding and saved['initial_model_state_sha256']==initial and saved['encoder_sha256']==encoder
        model.load_state_dict(saved['model'],strict=True)
        assert base.model_state_hash(model)==final['model_state_sha256']==saved['model_state_sha256'] and base.model_state_hash(model.encoder)==encoder
        control=next(x for x in controls['runs'] if x['fold']==fold and x['seed']==seed)
        verify(control['plan']);verify(control['final'])
        plan=read(control['plan']['path'])['plans']
        old=torch.load(control['final']['path'],map_location='cpu',weights_only=False)
        assert old['initial_model_state_sha256']==initial and old['completed_optimizer_steps']==600
        train=[r for r in records() if r['fold']!=fold]
        assert not {r['group_id'] for r in train}&{r['group_id'] for r in records() if r['fold']==fold}
        for step,(h,p,oh) in enumerate(zip(saved['history'],plan,old['history']),1):
            rr=base.engine.batch_records(train,seed,step,4)
            assert h['step']==p['step']==oh['step']==step
            assert h['sample_ids']==p['sample_ids']==oh['sample_ids']==[r['id'] for r in rr]
            assert h['aux_cache_sha256']==p['aux_cache_sha256']==oh['aux_cache_sha256']
            assert h['augmentation_parameter_sha256']==digest(p['augmentation_parameters'])
            assert len(h['actual_augmented_image_tensor_sha256'])==64
            for rec,pp in zip(rr,p['augmentation_parameters']):
                bb=base.scale_boxes(rec['boxes'],rec['width'],rec['height'],448)
                assert parameters(seed,step,rec['id'],bb)==pp
                bb2=transformed_boxes(bb,pp['scale'],pp['tx'],pp['ty'])
                assert acceptable(bb2) and len(bb2)==len(bb);plan_presentations+=1
            if step in (1,200,400,600):
                real=batch(rr,p);actual=tensor_hash(real['image']);assert actual==h['actual_augmented_image_tensor_sha256']
                pixelchecks.append(dict(fold=fold,seed=seed,step=step,batch_tensor_sha256=actual,images=4))
        journal=[json.loads(x) for x in (directory.parent/'optimizer_executions.jsonl').read_text('utf-8').splitlines() if x.strip()]
        assert len(saved['history'])==len(plan)==len(journal)==600
        assert [x['step'] for x in journal]==list(range(1,601))
        assert all(x['binding_sha256']==binding and math.isfinite(x['loss']) for x in journal)
        total+=len(journal);historychecks.append(dict(fold=fold,seed=seed,final=entry(final['path']),steps=600,strict_reload=True,encoder_unchanged=True,paired_control_initial_and_orders=True))
        del saved,old
    del model
    assert total==5400 and plan_presentations==21600 and len(pixelchecks)==36
    rows=read(ROOT/'results/oof_records.json')['records'];assert len(rows)==234
    imagechecks=[];targets=[];newfiles=0
    for row in rows:
        ident=row['id'];rec=legacy[ident];fold,seed=row['fold'],row['seed'];gt=row['ground_truth_boxes_native']
        assert rec['fold']==fold and gt==rec['boxes'] and rec['sha256']==row['image_sha256']
        meta=transaction(Path(row['center_heatmap']).with_suffix('.json'))
        assert meta['final_sha256']==row['final_sha256']
        if row['arm']==ARM:assert meta['binding_sha256']==binding
        for x in meta['files']:verify(x)
        with np.load(row['center_heatmap'],allow_pickle=False) as z:
            for key in ('center_logits','center_probability','curve_logits','tangent','wh','offset'):assert np.isfinite(z[key]).all()
            assert z['center_probability'].shape==(112,112) and z['wh'].shape==(2,112,112)
            predicted=base.original_predictions(a.decode448(z,.3,.3),row['width'],row['height'],448)
            raw=base.original_predictions(a.decode448(z,0.,1.),row['width'],row['height'],448)
            a.check_prediction_arrays(predicted,row['predictions_native']);a.check_prediction_arrays(raw,row['top10_candidates_before_threshold_and_nms_native'])
            metric=a.match(predicted,gt)
            for key in ('tp','fp','fn','gt_count'):assert metric[key]==row[key]
            matched={gi for pi,gi in metric['pairs']};ov=a.overlaps(a.boxes(raw),gt)
            for gi,box in enumerate(gt):
                compatible=np.flatnonzero(ov[:,gi]>.5)
                if gi in matched:category='detected'
                elif len(compatible) and max(raw[j]['score'] for j in compatible)<.3:category='iou_compatible_raw_below_0.3'
                elif len(compatible):category='competition_or_nms'
                else:category='no_iou_compatible_top10'
                x,y=np.floor((np.asarray(box[:2])+np.asarray(box[2:]))/2*np.array([112/row['width'],112/row['height']])).astype(int)
                targets.append(dict(arm=row['arm'],fold=fold,seed=seed,id=ident,gt_index=gi,category=category,
                    positive_cell_probability=float(z['center_probability'][y,x]),raw_best_iou=float(ov[:,gi].max()),
                    compatible_max_score=max(raw[j]['score'] for j in compatible) if len(compatible) else None))
        imagechecks.append(dict(arm=row['arm'],fold=fold,seed=seed,id=ident,**{k:metric[k] for k in ('tp','fp','fn','gt_count')}))
        newfiles+=int(row['arm']==ARM)
    assert newfiles==117 and len(targets)==270
    for arm in (CONTROL,ARM):
        for seed in SEEDS:
            rr=[r for r in rows if r['arm']==arm and r['seed']==seed]
            assert len(rr)==39 and len({r['id'] for r in rr})==39 and sum(r['gt_count'] for r in rr)==45
            actual=a.pooled([a.match(r['predictions_native'],r['ground_truth_boxes_native']) for r in rr])
            reported=next(x for x in summary['seed_metrics'] if x['arm']==arm and x['seed']==seed)
            a.check_metrics(actual,reported)
            for iou in (.1,.2,.3,.4,.5,.6,.7,.75,.8,.9):
                actual=a.pooled([a.match(r['predictions_native'],r['ground_truth_boxes_native'],iou) for r in rr])
                reported=next(x for x in summary['supplementary_iou_metrics'] if x['arm']==arm and x['seed']==seed and x['strict_iou']==iou)
                a.check_metrics(actual,reported)
            centers=a.pooled([a.match(r['predictions_native'],r['ground_truth_boxes_native'],center=True) for r in rr])
            reported=next(x for x in summary['supplementary_center_metrics'] if x['arm']==arm and x['seed']==seed);a.check_metrics(centers,reported)
    from collections import Counter
    miss={}
    for arm in (CONTROL,ARM):
        rr=[r for r in targets if r['arm']==arm]
        groups={}
        for r in rr:groups.setdefault((r['id'],r['gt_index']),[]).append(r)
        miss[arm]=dict(counts=dict(Counter(r['category'] for r in rr)),positive_cell_mean=float(np.mean([r['positive_cell_probability'] for r in rr])),
            persistent_all3_missed=sum(all(r['category']!='detected' for r in rs) for rs in groups.values()))
    csvfile(ROOT/'review/gt_diagnosis.csv',targets)
    value=dict(status='PASS_LOCAL_NUMERIC_AUDIT',same_author=True,independent_P2=False,binding_sha256=binding,
        created_utc=utc_now(),original_child_exit_code=exit_receipt['exit_code'],finals=historychecks,
        exact_training_steps=total,all_paired_augmentation_presentations=plan_presentations,
        sampled_reconstructed_augmentation_batches=pixelchecks,sampled_images=144,
        all_augmented_pixel_arrays_reconstructed=False,all234cached_decodes=True,new117=True,miss_diagnosis=miss,
        metrics=summary['mean_and_sample_sd'],summary=entry(ROOT/'results/summary.json'),gt_csv=entry(ROOT/'review/gt_diagnosis.csv'),
        matching='Separate GT-bitmask dynamic programming vs runnerSciPy matching; strict >IoU',
        actual_visual_QA_separate=True,optimizer_calls=0,cuda_model_forwards=0,scope=SCOPE)
    immutable(ROOT/'review/numeric_audit.json',value)
    print(json.dumps(dict(status=value['status'],miss_diagnosis=miss,metrics=value['metrics']),ensure_ascii=False),flush=True)


if __name__=='__main__':
    if '--fixtures-only' in sys.argv:
        result=a.fixture();immutable(ROOT/'review/metric_fixture.json',result);print(json.dumps(result),flush=True)
    else:audit()
