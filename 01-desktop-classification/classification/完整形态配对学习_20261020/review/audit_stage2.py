"""Post-exit, CPU-only, same-author numerical audit using separate NPZ decoding/matching.

No optimization or new model forward. All39resized real inputs are reconstructed
once, every5400 batch-stack SHA checked, and all1800unique new program groups
regenerated. Historical input reuse is explicit, not21600independent images.
"""
import sys,json,math,csv
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
from study import *
from shape_pairs import make_pair
sys.path.insert(0,str(PARENT/'review'))
import audit_results_v1 as a
from scipy.special import logsumexp

def transaction(path):
    v=read(path);assert digest(v['payload'])==v['payload_sha256'],str(path);return v['payload']

def check_csv(path,expected):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    assert len(rows)==len(expected),str(path)
    for got,wanted in zip(rows,expected):
        for k,v in wanted.items():
            s=got[k]
            if v is None:assert s==''
            elif isinstance(v,str):assert s==v
            elif isinstance(v,(dict,list)):assert json.loads(s)==v
            else:assert abs(float(s)-float(v))<1e-12,(path,k,s,v)

def audit_synthetic(binding,finals):
    data=read(ROOT/'results/synthetic_diagnostic.json');assert data['binding_sha256']==binding
    for f in data['files']:verify(f)
    manifest=read(ROOT/'data/diagnostic_manifest.json')['records'];assert len(manifest)==64
    old=read(ROOT/'data/control_references.json')['runs']
    identities={(r['arm'],r['fold'],r['seed']):r for r in finals}
    identities.update({(CONTROL,r['fold'],r['seed']):r['final'] for r in old})
    assert len(identities)==18
    recomputed=[]
    for (arm,fold,seed),final in identities.items():
        path=ROOT/'results/synthetic_diagnostic'/f'{arm}_fold{fold}_seed{seed}.json'
        meta=transaction(path)
        assert meta['final_sha256']==final['sha256'] and meta['binding_sha256']==binding
        assert meta['optimizer_calls']==0 and meta['model_state_before']==meta['model_state_after']==final['model_state_sha256']
        for f in meta['files']:verify(f)
        with np.load(path.with_suffix('.npz'),allow_pickle=False) as z:
            assert str(z['binding_sha256'].item())==binding and str(z['final_sha256'].item())==final['sha256']
            assert str(z['manifest_sha256'].item())==sha(ROOT/'data/diagnostic_manifest.json')
            dd=z['descriptors'].astype(np.float64)
        assert dd.shape==(64,4,1024) and np.isfinite(dd).all()
        assert np.allclose(np.linalg.norm(dd,axis=-1),1,atol=3e-6,rtol=0)
        assert len(meta['records'])==64
        for i,(d,row) in enumerate(zip(dd,meta['records'])):
            assert row['arm']==arm and row['fold']==fold and row['seed']==seed and row['diagnostic_step']==i+1
            reverse=d.reshape(4,64,16)[:,:,::-1].reshape(4,1024)
            cosine=np.maximum(d@d.T,d@reverse.T)
            logits=cosine/.2;np.fill_diagonal(logits,-np.inf)
            target=np.array([1,0,3,2]);loss=float(np.mean(logsumexp(logits,axis=1)-logits[np.arange(4),target]))
            retrieval=float(np.mean(np.argmax(logits,axis=1)==target))
            positive=float(cosine[np.arange(4),target].mean())
            others=float(cosine[np.array([0,0,1,1,2,2,3,3]),np.array([2,3,2,3,0,1,0,1])].mean())
            assert abs(loss-row['shape_pair_loss'])<3e-6
            assert retrieval==row['shape_pair_retrieval']
            assert abs(positive-row['shape_positive_similarity'])<2e-6 and abs(others-row['shape_other_similarity'])<2e-6
            recomputed.append(dict(arm=arm,fold=fold,seed=seed,step=i+1,loss=loss,retrieval=retrieval,positive=positive,other=others))
    assert len(recomputed)==1152
    check_csv(ROOT/'results/synthetic_diagnostic.csv',data['records'])
    for reported in data['summary']:
        rr=[r for r in recomputed if r['arm']==reported['arm'] and r['seed']==reported['seed']];assert len(rr)==192
        for src,dst in [('loss','loss'),('retrieval','retrieval'),('positive','positive_similarity'),('other','other_similarity')]:
            assert abs(float(np.mean([r[src] for r in rr]))-reported[dst])<3e-6
    return dict(source=entry(ROOT/'results/synthetic_diagnostic.json'),models=18,groups_per_model=64,actual_cached_descriptor_groups=1152,
        independent_numpy_loss_and_similarity_recalculation=True,model_forwards_in_this_audit=0,optimizer_calls=0,
        scope='64fixedsynthetic instance groups repeated under18models, not independent aurora labels or direct global-turn/physical-vorticity validation.')

def audit():
    receipt=read(ROOT/'results/launcher_exit.json');assert receipt['exit_code']==0
    binding=verify_binding();summary=read(ROOT/'results/summary.json')
    assert summary['binding_sha256']==binding and summary['formal_logical_updates']==5400
    locks=transaction(ROOT/'results/all_finals_lock.json');assert locks['binding_sha256']==binding and locks['all9_locked_before_heldout']
    assert len(locks['finals'])==9
    torch.set_num_threads(4);legacy={r['id']:r for r in records()};controls=read(ROOT/'data/control_references.json')
    model=base.new_model(torch.device('cpu'));initial=base.model_state_hash(model);encoder=base.model_state_hash(model.encoder)
    images={i:base.record_image(r,448) for i,r in legacy.items()}
    manifest=read(ROOT/'data/pair_manifest.json')['records'];pairindex={(p['seed'],p['step']):p for p in manifest}
    assert len(pairindex)==1800
    for i,p in enumerate(manifest,1):
        pair=make_pair(p['seed'],p['step'])
        assert all(pair[k]==p[k] for k in ('image_sha256','grid_sha256','metadata_sha256'))
        if i%600==0:print('Audit regenerated paired groups',i,flush=True)
    histories=[];total=0;presentations=0;reconstructed=0
    for final in locks['finals']:
        fold,seed=final['fold'],final['seed'];verify(final);directory=Path(final['path']).parent
        index=base.engine.verify_checkpoint_index(directory)
        assert [c['step'] for c in index['checkpoints']]==[200,400,600]
        assert final['sha256']==index['final']['sha256']==index['checkpoints'][-1]['sha256']
        for checkpoint in index['checkpoints']:
            cp=torch.load(directory/checkpoint['file'],map_location='cpu',weights_only=False)
            assert cp['protocol']==cfg() and cp['completed_optimizer_steps']==checkpoint['step'] and cp['binding_sha256']==binding
            assert cp['source_sha256']==base.SOURCE_SHA and cp['encoder_sha256']==encoder and cp['initial_model_state_sha256']==initial
            strict_reconstruct(model,cp);reconstructed+=1
        saved=torch.load(final['path'],map_location='cpu',weights_only=False);strict_reconstruct(model,saved)
        assert base.model_state_hash(model)==final['model_state_sha256']==saved['model_state_sha256'] and base.model_state_hash(model.encoder)==encoder
        control=next(x for x in controls['runs'] if x['fold']==fold and x['seed']==seed)
        verify(control['plan']);verify(control['final']);plan=read(control['plan']['path'])['plans']
        old=torch.load(control['final']['path'],map_location='cpu',weights_only=False)
        assert old['initial_model_state_sha256']==initial and old['completed_optimizer_steps']==600
        train=[r for r in legacy.values() if r['fold']!=fold]
        assert not {r['group_id'] for r in train}&{r['group_id'] for r in legacy.values() if r['fold']==fold}
        for step,(h,p,oh) in enumerate(zip(saved['history'],plan,old['history']),1):
            rr=base.engine.batch_records(train,seed,step,4)
            assert h['step']==p['step']==oh['step']==step
            assert h['sample_ids']==p['sample_ids']==oh['sample_ids']==[r['id'] for r in rr]
            assert h['aux_cache_sha256']==p['aux_cache_sha256']==oh['aux_cache_sha256']
            assert p['pair']==pairindex[(seed,step)]
            for key in ('image','grid','metadata'):assert h['pair_'+key+'_sha256']==p['pair'][key+'_sha256']
            assert tensor_hash(torch.stack([images[i] for i in h['sample_ids']]))==h['actual_real_image_tensor_sha256']
            for key in ('loss','real_detection_loss','aux_curve','aux_axial','shape_pair_loss','shape_weighted_loss','shape_pair_retrieval','shape_positive_similarity','shape_other_similarity'):
                assert math.isfinite(h[key]),(fold,seed,step,key)
            assert abs(h['shape_weighted_loss']-.1*h['shape_pair_loss'])<2e-7
            assert 0<=h['shape_pair_retrieval']<=1 and h['shape_pair_loss']>=-1e-6
            presentations+=len(rr)
        journal=[json.loads(x) for x in (directory.parent/'optimizer_executions.jsonl').read_text('utf-8').splitlines() if x.strip()]
        assert len(saved['history'])==len(plan)==len(journal)==600 and [r['step'] for r in journal]==list(range(1,601))
        assert all(r['binding_sha256']==binding and math.isfinite(r['loss']) for r in journal)
        total+=len(journal);histories.append(dict(fold=fold,seed=seed,final=entry(final['path']),steps=600,
            exact_delta_reconstruction=True,strict_complete_state_reload=True,encoder_unchanged=True,paired_control_initial_and_orders=True,all600_real_batch_tensor_hashes_checked=True))
        print('Audit checkpoint/history',fold,seed,flush=True);del saved,old
    del model,images
    assert total==5400 and presentations==21600 and reconstructed==27
    rows=read(ROOT/'results/oof_records.json')['records'];assert len(rows)==234
    targets=[];newfiles=0
    for row in rows:
        rec=legacy[row['id']];gt=row['ground_truth_boxes_native'];fold,seed=row['fold'],row['seed']
        assert rec['fold']==fold and gt==rec['boxes'] and rec['sha256']==row['image_sha256']
        meta=transaction(Path(row['center_heatmap']).with_suffix('.json'));assert meta['final_sha256']==row['final_sha256']
        if row['arm']==ARM:assert meta['binding_sha256']==binding
        for f in meta['files']:verify(f)
        with np.load(row['center_heatmap'],allow_pickle=False) as z:
            for key in ('center_logits','center_probability','curve_logits','tangent','wh','offset'):assert np.isfinite(z[key]).all()
            assert z['center_probability'].shape==(112,112) and z['wh'].shape==(2,112,112)
            predicted=base.original_predictions(a.decode448(z,.3,.3),row['width'],row['height'],448)
            raw=base.original_predictions(a.decode448(z,0.,1.),row['width'],row['height'],448)
            a.check_prediction_arrays(predicted,row['predictions_native']);a.check_prediction_arrays(raw,row['top10_candidates_before_threshold_and_nms_native'])
            metric=a.match(predicted,gt)
            for key in ('tp','fp','fn','gt_count'):assert metric[key]==row[key]
            matched={gi for pi,gi in metric['pairs']};overlap=a.overlaps(a.boxes(raw),gt)
            for gi,box in enumerate(gt):
                compatible=np.flatnonzero(overlap[:,gi]>.5)
                if gi in matched:category='detected'
                elif len(compatible) and max(raw[j]['score'] for j in compatible)<.3:category='iou_compatible_raw_below_0.3'
                elif len(compatible):category='competition_or_nms'
                else:category='no_iou_compatible_top10'
                x,y=np.floor((np.asarray(box[:2])+np.asarray(box[2:]))/2*np.array([112/row['width'],112/row['height']])).astype(int)
                targets.append(dict(arm=row['arm'],fold=fold,seed=seed,id=row['id'],gt_index=gi,category=category,
                    positive_cell_probability=float(z['center_probability'][y,x]),raw_best_iou=float(overlap[:,gi].max()),
                    compatible_max_score=max(raw[j]['score'] for j in compatible) if len(compatible) else None))
        newfiles+=int(row['arm']==ARM)
    assert newfiles==117 and len(targets)==270
    for arm in (CONTROL,ARM):
        for seed in SEEDS:
            rr=[r for r in rows if r['arm']==arm and r['seed']==seed]
            assert len(rr)==len({r['id'] for r in rr})==39 and sum(r['gt_count'] for r in rr)==45
            reported=next(r for r in summary['seed_metrics'] if r['arm']==arm and r['seed']==seed)
            a.check_metrics(a.pooled([a.match(r['predictions_native'],r['ground_truth_boxes_native']) for r in rr]),reported)
            for fold in range(3):
                fr=[r for r in rr if r['fold']==fold];assert sum(r['gt_count'] for r in fr)==15
                reported_fold=next(r for r in summary['fold_metrics'] if r['arm']==arm and r['seed']==seed and r['fold']==fold)
                a.check_metrics(a.pooled([a.match(r['predictions_native'],r['ground_truth_boxes_native']) for r in fr]),reported_fold)
            for iou in (.1,.2,.3,.4,.5,.6,.7,.75,.8,.9):
                reported=next(r for r in summary['supplementary_iou_metrics'] if r['arm']==arm and r['seed']==seed and r['strict_iou']==iou)
                a.check_metrics(a.pooled([a.match(r['predictions_native'],r['ground_truth_boxes_native'],iou) for r in rr]),reported)
            reported=next(r for r in summary['supplementary_center_metrics'] if r['arm']==arm and r['seed']==seed)
            a.check_metrics(a.pooled([a.match(r['predictions_native'],r['ground_truth_boxes_native'],center=True) for r in rr]),reported)
        for key in ('f1','precision','recall'):
            vals=[r[key] for r in summary['seed_metrics'] if r['arm']==arm]
            assert abs(float(np.mean(vals))-summary['mean_and_sample_sd'][arm][key]['mean'])<1e-12
            assert abs(float(np.std(vals,ddof=1))-summary['mean_and_sample_sd'][arm][key]['sample_sd'])<1e-12
    for reported in summary['paired_differences']:
        old=next(r for r in summary['seed_metrics'] if r['arm']==CONTROL and r['seed']==reported['seed'])
        new=next(r for r in summary['seed_metrics'] if r['arm']==ARM and r['seed']==reported['seed'])
        for key in ('tp','fp','fn','f1'):assert abs((new[key]-old[key])-reported[key+'_change'])<1e-12
    for csvname,key in [('seed_metrics','seed_metrics'),('fold_metrics','fold_metrics'),('iou_metrics','supplementary_iou_metrics'),('center_metrics','supplementary_center_metrics'),('paired_differences','paired_differences')]:
        check_csv(ROOT/f'results/{csvname}.csv',summary[key])
    check_csv(ROOT/'results/oof_source.csv',[dict(id=r['id'],arm=r['arm'],seed=r['seed'],fold=r['fold'],tp=r['tp'],fp=r['fp'],fn=r['fn'],
        ground_truth=r['ground_truth_boxes_native'],predictions=r['predictions_native'],raw_top10=r['top10_candidates_before_threshold_and_nms_native'],
        final_sha256=r['final_sha256'],image_sha256=r['image_sha256'],center_heatmap=r['center_heatmap']) for r in rows])
    from collections import Counter
    miss={}
    for arm in (CONTROL,ARM):
        rr=[r for r in targets if r['arm']==arm];groups={}
        for r in rr:groups.setdefault((r['id'],r['gt_index']),[]).append(r)
        miss[arm]=dict(counts=dict(Counter(r['category'] for r in rr)),positive_cell_mean=float(np.mean([r['positive_cell_probability'] for r in rr])),
            persistent_all3_missed=sum(all(r['category']!='detected' for r in rs) for rs in groups.values()))
    csvfile(ROOT/'review/gt_diagnosis.csv',targets)
    diag=audit_synthetic(binding,locks['finals'])
    value=dict(status='PASS_LOCAL_NUMERIC_AUDIT',same_author=True,independent_P2=False,binding_sha256=binding,created_utc=utc_now(),
        original_child_exit_code=receipt['exit_code'],finals=histories,exact_training_steps=total,all_paired_real_presentations=presentations,
        unique_real_images_resized_once=39,all5400_real_batch_stack_hashes_recomputed=True,
        all1800_program_groups_regenerated=True,unique_new_program_frames=7200,reused_training_presentations=21600,
        strict_checkpoint_reconstructions=27,strict_final_reconstructions=9,all234cached_decodes=True,new117=True,
        miss_diagnosis=miss,metrics=summary['mean_and_sample_sd'],summary=entry(ROOT/'results/summary.json'),
        synthetic_representation_diagnostic=diag,gt_csv=entry(ROOT/'review/gt_diagnosis.csv'),
        matching='Separate GT-bitmask dynamic programming vs runnerSciPy; strict >IoU.',
        all7comparison_csvs_checked=True,actual_visual_QA_separate=True,optimizer_calls=0,cuda_model_forwards=0,scope=SCOPE)
    immutable(ROOT/'review/numeric_audit.json',value)
    print(json.dumps(dict(status=value['status'],miss_diagnosis=miss,metrics=value['metrics']),ensure_ascii=False),flush=True)

if __name__=='__main__':
    if '--fixtures-only' in sys.argv:
        v=a.fixture();immutable(ROOT/'review/metric_fixture.json',v);print(json.dumps(v),flush=True)
    else:audit()
