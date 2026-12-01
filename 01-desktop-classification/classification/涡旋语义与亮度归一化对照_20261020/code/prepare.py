"""Build the preregistered plans, not outcomes. No model updates or heldout inference."""
from study import *
from photometry import VERSION as LCN_VERSION,SIGMA_FRACTION,NOISE_FLOOR,CLIP,transform
from semantic_shapes import make_group,POS_FAMILIES,NEG_FAMILIES,VERSION as GENERATOR

def prepare():
    assert not (ROOT/'results/binding.json').exists()
    assert sha(PARENT/'results/binding.json')==PARENT_SHA
    parent=read(PARENT/'protocol.json')
    protocol=dict(schema_version=1,stage='vortex_semantic_and_local_brightness_factorial_screen',
        authorization='User explicitly approved this four-group experiment and paper-ready records on2026-10-20; previous GPU and historical39 date-group CV permission persists.',
        hypothesis='Explicit procedural vortex-category supervision and object-blind local photometric normalization may reduce ordinary-curvature and bright-region detections. Neither benefit is assumed.',
        parent_root=str(PARENT),parent_binding_sha256=PARENT_SHA,source=parent['source'],source_sha256=base.SOURCE_SHA,scope=SCOPE,
        cells=[dict(arm=CONTROL,lcn=False,extra_semantic=False,reused=True),dict(arm=ARMS[0],lcn=True,extra_semantic=False,reused=False),
               dict(arm=ARMS[1],lcn=False,extra_semantic=True,reused=False),dict(arm=ARMS[2],lcn=True,extra_semantic=True,reused=False)],
        screen=dict(seeds=[26],folds=3,new_models=9,new_optimizer_updates=5400,run_order='fold0..2, then B10/B01/B11'),
        confirmation=dict(only_candidate=CANDIDATE,additional_seeds=[42,2026],new_models_if_qualified=6,new_updates_if_qualified=3600,
            gate=dict(screen_pooled_f1_gain_at_least=.02,fn_increase_at_most=0,fp_increase_at_most=1,local_numeric_audit_must_pass=True),
            no_candidate_replacement=True,no_third_round=True,selection_scope='Historical internal development OOF; additional seeds test fine-tuning stability, not independent event generalization.'),
        steps=600,real_input_size=448,real_batch=4,real_microbatch=2,aux_size=224,aux_batch=2,aux_microbatch=2,
        learning_rate=.0001,weight_decay=.01,optimizer='AdamW',encoder_frozen=True,precision='float32; no AMP',real_augmentation=False,
        paired='Same G1A0 source, initial full model and encoder, real sample order, old geometry replay cache and optimizer600. No previous failed augmentation or path-instance contrast. Extra semantic groups cost extra compute.',
        architecture='Unmodified pinned ResolutionDetector; existing center/wh/offset heads. No extra learnable parameters, local verifier or second-pass inference. One whole-image448 forward.',
        photometry=dict(version=LCN_VERSION,sigma_fraction=SIGMA_FRACTION,noise_floor=NOISE_FLOOR,clip_standard_units=CLIP,
            luminance_weights=[.2126,.7152,.0722],circle_center='(size-1)/2',circle_radius_fraction=.49,
            formula='Inside circle:0.5+clip((RGB-local_mean_Y)/sqrt(local_var_Y+0.03^2),-3,3)/6; Gaussian support normalized over circle; outside retain original RGB.',
            gaussian_truncate=3.,training_and_inference=True,fit_from_other_images=False,reads_GT=False,warps_coordinates=False,
            applied_to=['real448','old_aux224','extra_semantic224'],risk='Noise/clipping may damage weak detail. Not exact brightness invariance or a physical illumination decomposition for self-emitting aurora.'),
        semantic=dict(version=GENERATOR,positive_families=list(POS_FAMILIES),negative_families=list(NEG_FAMILIES),
            positive='Monotone-radius spiral,0.8..1.55turns; variable pose, ellipse, size, contrast. Known renderer bounding box.',
            negative='Procedural ordinary arcs/S/wavy/straight/point/constant-radius ring only. Do not relabel natural curves, hooks, broken aurora or unreviewed real regions.',
            size=224,batch=4,microbatch=2,order=['positive_dim','negative_dim','positive_bright','negative_bright'],
            loss='Same center focal+10*wh/224 L1+offset smoothL1; full4-image denominator2 positives, including negative-image focal terms.',
            weight=.25,old_geometry_loss_weight=1.,generator_uses_real_backgrounds=False,
            brightness_control='Each dim/bright positive-negative pair has exactly the same foreground area and foreground/background intensity distributions within the circle. Shared background ranking field. Effective line width varies with path length; no claim to remove all shortcuts.',
            seed='SHA256(version/split/fine_tuning_seed/step), local NumPy RNG; folds and semantic arms share exactly the same group.',
            unique_train_groups_locked=1800,unique_train_frames_locked=7200,screen_unique_groups_used=600,screen_extra_presentations=14400,
            label_scope='Procedural semantic labels, not real expert classes, masks, dynamics, physical vorticity, or natural necessary/sufficient vortex criteria.'),
        inference=dict(score_threshold=.3,nms_iou=.3,strict_iou_greater_than=.5,topk=10,peak_window=5,checkpoint='fixed final600',
            all_phase_finals_locked_before_heldout=True,threshold_search=False,best_weight_selection=False),
        evaluation='Each arm-seed pools TP/FP/FN across39OOF images/45boxes; never averagefold F1. Preserve IoU series, raw top10 proposals, center and low-score diagnostics.',
        diagnostic=dict(groups=32,split='diagnostic',seed=90317,used_for_selection=False,after_all_phase_finals_lock=True,
            measures='Procedural detection F1 and negative FP/image separately by dim/bright, same fixed threshold. Not natural aurora or independent generator-family generalization.'),
        budget=dict(max_new_models=15,max_formal_updates=9000,screen_real_presentations=21600,checkpoint_steps=[200,400,600],
            checkpoint_format='exact_nonencoder_delta_v1 plus optimizer/RNG/history; signed source reconstructs frozenencoder, full keys strict=True and full stateSHA equality.',
            preflight_optimizer_updates_max=8,preflight_real_optimizer_updates=0,prior_superseded_synthetic_preflight_updates=3,new_disk_budget_GiB=1.5,free_storage_floor_GiB=1.5,
            equal_real_budget=True,equal_FLOPs=False,no_infinite_search=True),
        interpretations=['Repeated historical development, no new event/expert/negative validation.','Frozen DINO does not acquire new domain weights.',
            'One source pretraining seed; micro-finetuning repeats are not independent pretraining replicates.',
            'The semantic treatment includes its extra synthetic compute; no compute-matched placebo so it does not isolate semantic information from extra training.'],
        independent_P1=False,independent_P2=False)
    immutable(ROOT/'protocol.json',protocol)
    p=ROOT/'data/legacy39.json';p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():p.write_bytes((PARENT/'data/legacy39.json').read_bytes())
    assert sha(p)==sha(PARENT/'data/legacy39.json')
    immutable(ROOT/'data/authorization.json',dict(current_experiment_approved=True,date='2026-10-20',
        user_request='可以，按照这个思路进行实验，记得随时记录，方便写论文',historical_CV=entry(PARENT/'data/authorization_reference.json'),
        existing_GPU_authorization=True,old_data_or_experiments_mutated=False))
    groups=[]
    for seed in (26,42,2026):
        for step in range(1,601):
            g=make_group(seed,step)
            groups.append(dict(seed=seed,step=step,image_sha256=g['image_sha256'],target_sha256=g['target_sha256'],
                metadata_sha256=g['metadata_sha256'],positive_family=g['metadata']['positive_family'],negative_family=g['metadata']['negative_family']))
        print(json.dumps(dict(preparing='synthetic_manifest',seed=seed,groups=len(groups))),flush=True)
    immutable(ROOT/'data/semantic_manifest.json',dict(records=groups,unique_groups=1800,images=7200,arrays_generated_on_demand=True))
    gi={(r['seed'],r['step']):r for r in groups};controls=[];index=base.cache_index();rr=records()
    for fold in range(3):
        training=[r for r in rr if r['fold']!=fold]
        for seed in (26,42,2026):
            lp=PARENT/f'results/runs/fold_{fold}/seed_{seed}/final_lock.json';lock=read(lp)
            assert digest(lock['payload'])==lock['payload_sha256']
            final=lock['payload']['final'];verify(final);cp=torch.load(final['path'],map_location='cpu',weights_only=False)
            assert cp['completed_optimizer_steps']==600 and cp['source_sha256']==base.SOURCE_SHA
            plans=[]
            for step,h in enumerate(cp['history'],1):
                chosen=base.engine.batch_records(training,seed,step,4);ids=[r['id'] for r in chosen]
                assert ids==h['sample_ids'] and h['aux_cache_sha256']==index[(seed,step)]['sha256']
                assert not {r['group_id'] for r in chosen}&{r['group_id'] for r in rr if r['fold']==fold}
                plans.append(dict(step=step,sample_ids=ids,aux_cache_sha256=h['aux_cache_sha256'],semantic=gi[(seed,step)]))
            planpath=ROOT/f'data/plans/fold_{fold}_seed_{seed}.json';immutable(planpath,dict(plans=plans,fold=fold,seed=seed))
            controls.append(dict(fold=fold,seed=seed,final=final,final_lock=entry(lp),plan=entry(planpath),
                evaluation_receipt=entry(PARENT/f'results/runs/fold_{fold}/seed_{seed}/evaluation/complete.json'),
                initial_model_state_sha256=cp['initial_model_state_sha256'],encoder_sha256=cp['encoder_sha256']))
            del cp
    immutable(ROOT/'data/control_references.json',dict(runs=controls,oof_records=entry(PARENT/'results/oof_records.json'),summary=entry(PARENT/'results/summary.json')))
    diagnostic=[]
    for step in range(1,33):
        g=make_group(90317,step,'diagnostic');diagnostic.append(dict(step=step,image_sha256=g['image_sha256'],target_sha256=g['target_sha256'],metadata_sha256=g['metadata_sha256']))
    immutable(ROOT/'data/diagnostic_manifest.json',dict(records=diagnostic,used_for_training=False,used_for_selection=False))
    atomic_json(ROOT/'review/work_status.json',dict(state='prepared_pending_executable_preflight',real_optimizer_updates=0,updated_utc=utc_now()))
    if not (ROOT/'review/milestones.json').exists():atomic_json(ROOT/'review/milestones.json',dict(records=[]))
    status('prepared_pending_preflight',formal_optimizer_updates=0,synthetic_groups_locked=1800,paired_run_plans=9)

def bind():
    pre=read(ROOT/'review/preflight.json');assert pre['status']=='PASS' and pre['real_optimizer_updates']==0
    for x in pre['code_and_protocol']:verify(x)
    parent=read(PARENT/'results/binding.json');assert digest(parent['payload'])==parent['payload_sha256']
    deps=parent['payload']['files']+parent['payload']['dependencies']+[entry(PARENT/'results/binding.json')]
    refs=read(ROOT/'data/control_references.json');deps += [refs['oof_records'],refs['summary']]
    for r in refs['runs']:deps += [r['final'],r['final_lock'],r['evaluation_receipt']]+read(r['evaluation_receipt']['path'])['files']
    visual=read(ROOT/'data/input_visual_acceptance.json');assert visual['status']=='PASS' and visual['actually_opened']
    deps += visual['files']+[pre['objective_checks']['checkpoint']]
    keyed={x['path']:x for x in deps}
    for x in keyed.values():verify(x)
    frozen=frozen_paths();require_space()
    payload=dict(root=str(ROOT),frozen_set=[str(p.relative_to(ROOT)) for p in frozen],files=[entry(p) for p in frozen],
        dependencies=sorted(keyed.values(),key=lambda x:x['path']),source_sha256=base.SOURCE_SHA,
        environment=dict(python=sys.executable,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()),
        review='Same-author local executable synthetic-only preflight, not independent P1',scope=SCOPE)
    b=commit(ROOT/'results/binding.json',payload);print(json.dumps(dict(binding_sha256=b,files=len(frozen),dependencies=len(keyed))),flush=True)
if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='bind':bind()
    elif sys.argv[1]=='verify':print(json.dumps(dict(status='PASS',binding_sha256=verify_binding())))
    else:raise ValueError('prepare/bind/verify')
