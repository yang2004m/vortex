"""Create frozen paired plans, then bind only after executable preflight PASS."""
import sys
from study import *
from augmentation import parameters,transformed_boxes,acceptable


def prepare():
    assert not (ROOT/'results/binding.json').exists()
    assert sha(PARENT/'results/binding.json')==PARENT_SHA
    parent=read(PARENT/'protocol.json')
    protocol=dict(schema_version=1,stage='1_data_augmentation_only',name='448 target-preserving real appearance/position/scale augmentation',
        authorization='User explicitly approved continuing the diagnosis-derived improvement plan; earlier GPU and historical39 groupedCV permission persists.',
        hypothesis='Improve heldout-date target confidence and reduce true misses by learning appearance/position/scale invariance rather than memorizing25-27training images.',
        parent_root=str(PARENT),parent_binding_sha256=PARENT_SHA,source=parent['source'],scope=SCOPE,
        arms=[CONTROL,ARM],reuse_control_models=9,formal_new_models=9,seeds=list(SEEDS),folds=3,steps=600,
        real_input_size=448,real_batch=4,real_microbatch=2,aux_batch=2,aux_microbatch=2,
        learning_rate=.0001,weight_decay=.01,optimizer='AdamW',encoder_frozen=True,geometry_weight=1.,precision='float32; no AMP',
        architecture='Identical pinned ResolutionDetector, single whole-image forward at inference; no ROI verifier or extra head.',
        objective=parent['objective'],paired_controls='Same initial state/source,600optimizersteps,realimageorder,aux224cacheandloss; only realtrainingimage/boxaugmentation changes.',
        augmentation=dict(probability=.8,scale=[.9,1.1],translation_fraction=[-.04,.04],gamma=[.8,1.25],gain=[.8,1.2],bias=[-.02,.02],
            blur_probability=.25,blur_sigma=[.35,.9],blur_kernel=5,noise_sigma=[0,.015],noise='shared monochrome Gaussian',
            interpolation='CPU bilinear grid_sample, align_corners=False, zero padding, continuous pixel-edge xyxy',
            affine_attempts=16,fallback='identity affine; all targets preserved; no clipping/dropping/collision',
            random_key='SHA256(aug448_v1/seed/step/id), stateless local numpy RNG; no global RNG interference',
            flips_or_rotation=False,holdout_augmentation=False,real_pseudo_masks=False),
        selection=parent['selection'],budget=dict(formal_new_updates=5400,formal_actual_real_presentations=21600,
            checkpoint_steps=[200,400,600],final='fixed final600 bytecopy',preflight_synthetic_optimizer_calls_max=12,
            free_storage_floor_GiB=1.5,new_disk_budget_GiB=4.5,no_unlimited_search=True,no_automatic_retrain_controls=True),
        inference=dict(score_threshold=.3,nms_iou=.3,strict_iou_greater_than=.5,topk=10,peak_window=5,
            all9finals_locked_before_holdout=True,source_weight_selection=False,threshold_search=False),
        interpretation='Repeated historical39/45/28date exploratory development. Not new independent events or expert ground truth; FP on positive images is not deployment-negative performance. Same-source three fine-tuning seeds.',
        subsequent_stage='Prepare separately signed shape-paired synthetic-learning contrast after stage1 results; no architecture/center-loss/threshold changes mixed into this stage.',
        independent_P1=False,independent_P2=False,
        references=['https://arxiv.org/abs/1703.06907','https://docs.pytorch.org/docs/2.5/generated/torch.nn.functional.grid_sample.html'])
    immutable(ROOT/'protocol.json',protocol)
    for source,dest in [(PARENT/'data/legacy39.json',ROOT/'data/legacy39.json')]:
        if dest.exists():assert sha(dest)==sha(source)
        else:dest.write_bytes(source.read_bytes())
    immutable(ROOT/'data/authorization.json',dict(user_approved_augmentation_and_shape_learning=True,
        historical39_authorization=entry(PARENT/'data/authorization_reference.json'),scope='Same date-group OOF, original data/old results unchanged; first bounded stage only5400updates.'))
    rr=records();index=base.cache_index();controls=[];audit=[]
    for fold in range(3):
        training=[r for r in rr if r['fold']!=fold]
        for seed in SEEDS:
            lock=read(PARENT/f'results/runs/fold_{fold}/seed_{seed}/final_lock.json')
            assert digest(lock['payload'])==lock['payload_sha256']
            final=lock['payload']['final'];verify(final)
            cp=torch.load(final['path'],map_location='cpu',weights_only=False)
            assert cp['completed_optimizer_steps']==600 and cp['source_sha256']==base.SOURCE_SHA
            plans=[]
            for step,h in enumerate(cp['history'],1):
                chosen=base.engine.batch_records(training,seed,step,4)
                ids=[r['id'] for r in chosen]
                assert ids==h['sample_ids'] and h['aux_cache_sha256']==index[(seed,step)]['sha256']
                pp=[parameters(seed,step,r['id'],base.scale_boxes(r['boxes'],r['width'],r['height'],448)) for r in chosen]
                plans.append(dict(fold=fold,seed=seed,step=step,sample_ids=ids,aux_cache_sha256=h['aux_cache_sha256'],augmentation_parameters=pp))
            plan_path=ROOT/f'data/plans/fold_{fold}_seed_{seed}.json'
            immutable(plan_path,dict(plans=plans,fold=fold,seed=seed,control_final_sha256=final['sha256']))
            controls.append(dict(fold=fold,seed=seed,final=final,final_lock=entry(PARENT/f'results/runs/fold_{fold}/seed_{seed}/final_lock.json'),
                evaluation_receipt=entry(PARENT/f'results/runs/fold_{fold}/seed_{seed}/evaluation/complete.json'),plan=entry(plan_path),
                initial_model_state_sha256=cp['initial_model_state_sha256'],encoder_sha256=cp['encoder_sha256']))
            del cp
    immutable(ROOT/'data/control_references.json',dict(runs=controls,oof_records=entry(PARENT/'results/oof_records.json'),summary=entry(PARENT/'results/summary.json')))
    preselected=sorted(rr,key=lambda r:digest(dict(id=r['id'],purpose='augmentation448_fixed_cases_v1')))[:4]
    immutable(ROOT/'data/case_selection.json',dict(rule='SHA-ranked4images before new training, independent of new outcomes',ids=[r['id'] for r in preselected],visual_seed=26))
    status('prepared_pending_preflight',paired_runs=9,paired_step_plans=5400,real_training_image_presentations=21600,source_sha256=base.SOURCE_SHA)


def bind():
    pre=read(ROOT/'review/preflight.json');assert pre['status']=='PASS'
    for x in pre['code_and_protocol']:verify(x)
    assert pre['formal_protocol']['sha256']==sha(ROOT/'protocol.json')
    parent=read(PARENT/'results/binding.json');assert sha(PARENT/'results/binding.json')==PARENT_SHA
    assert digest(parent['payload'])==parent['payload_sha256']
    all_entries=parent['payload']['files']+parent['payload']['dependencies']+[entry(PARENT/'results/binding.json')]
    controls=read(ROOT/'data/control_references.json')
    all_entries += [controls['oof_records'],controls['summary']]
    for r in controls['runs']:
        all_entries += [r['final'],r['final_lock'],r['evaluation_receipt']]
        receipt=read(r['evaluation_receipt']['path']);all_entries+=receipt['files']
    keyed={x['path']:x for x in all_entries}
    for x in keyed.values():verify(x)
    frozen=frozen_paths()
    payload=dict(root=str(ROOT),frozen_set=[str(x.relative_to(ROOT)) for x in frozen],files=[entry(x) for x in frozen],
        dependencies=list(sorted(keyed.values(),key=lambda x:x['path'])),source_sha256=base.SOURCE_SHA,
        environment=dict(python=sys.executable,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()),
        review='same-author executable local preflight, not independent P1',scope=SCOPE)
    print(json.dumps(dict(binding_sha256=commit(ROOT/'results/binding.json',payload),dependencies=len(keyed)),ensure_ascii=False),flush=True)


if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='bind':bind()
    elif sys.argv[1]=='verify':print(json.dumps(dict(status='PASS',binding_sha256=verify_binding())))
    else:raise ValueError('prepare/bind/verify')
