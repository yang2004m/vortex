"""Prepare before any new real optimizer call; bind after executable/visual checks."""
from study import *
from shape_pairs import make_pair,GENERATOR,PAIR_TYPES

def prepare():
    assert not (ROOT/'results/binding.json').exists()
    prior=read(STAGE1/'review/local_stage_acceptance.json')
    assert prior['status']=='LOCAL_STAGE_COMPLETE_PENDING_INDEPENDENT_REVIEW' and prior['new_mean_f1']<prior['control_mean_f1']
    assert sha(PARENT/'results/binding.json')==PARENT_SHA
    parent=read(PARENT/'protocol.json')
    protocol=dict(schema_version=1,stage='2_complete_path_pair_learning',name='Whole-path appearance invariance on the detection representation',
        authorization='User approved diagnosis-derived generalization and complete-shape learning, GPU use and historical39 date-group CV. This is the second and last bounded comparison in that approved sequence.',
        hypothesis='An added same-path/different-appearance versus different-path/matched-appearance objective may improve the learned detection representation and heldout-date discrimination. It is an unproved small bounded trial, not an inference patch.',
        parent_root=str(PARENT),parent_binding_sha256=PARENT_SHA,source=parent['source'],stage1_result=entry(STAGE1/'review/local_stage_acceptance.json'),scope=SCOPE,
        arms=[CONTROL,ARM],reuse_control_models=9,formal_new_models=9,seeds=list(SEEDS),folds=3,steps=600,
        real_input_size=448,real_batch=4,real_microbatch=2,aux_batch=2,aux_microbatch=2,
        learning_rate=.0001,weight_decay=.01,optimizer='AdamW',encoder_frozen=True,geometry_weight=1.,precision='float32; no AMP',
        architecture='Identical pinned ResolutionDetector. A training-only forward hook reads existing64-channel detection_fusion; no new parameters, branch, head or local verifier. Single whole-image448 forward at inference.',
        objective=parent['objective']+' +0.1*four-anchor path-instance contrastive loss at temperature0.2',
        real_augmentation=False,paired_controls='Same source/initial model, real image order,600 optimizer steps, aux224cache/order/loss. Only the added synthetic path-pair objective and its extra training compute differ. Failed stage1augmentation is not carried over.',
        shape_pairs=dict(images_per_step=4,microbatch=2,input_size=224,geometries_per_group=2,views_per_geometry=2,
            order=['A0','A1','B0','B1'],positive_pairs=[[0,1],[2,3]],nuisance_shared_pairs=[[0,2],[1,3]],
            training_pair_cycle=[list(p) for p in PAIR_TYPES],common_envelope=True,
            gap='For same_with_gap, remove84/420points fromB rendering; both views ofB share the same interruption. All16path sample locations remain the complete procedural path, including the known interruption.',
            descriptor='16uniform-arclength interior samples of existing64-channel detection-fusion feature map, flattened in order and L2 normalized. Similarity is max of forward/reversed sequence cosine. CPU bilinear grid_sample avoids nondeterministic CUDA sampling backward.',
            temperature=.2,weight=.1,projection_head=False,weight_reason='One conservative predeclared auxiliary scale; no sweep or tuning on real OOF.',
            supervision='Instance/appearance pairs only, not binary vortex labels. No ordinary arc/hook, interrupted synthetic path or unreviewed real image is labelled a natural negative.',
            local_geometry='The original balanced curve/undirected axial auxiliary loss remains unchanged. No new real mask, temporal motion, physical vorticity or explicit cumulative-turn target is introduced.',
            random_key='SHA256(full-path-pair-v1/split/seed/step), local NumPy RNG only; same pairs for all date folds of a fine-tuning seed.',
            generator=entry(GENERATOR),real_image_backgrounds=False,manifest='All1800unique training groups generated and SHA-locked before training; arrays regenerated deterministically on demand.'),
        selection=parent['selection'],inference=dict(score_threshold=.3,nms_iou=.3,strict_iou_greater_than=.5,topk=10,peak_window=5,
            all9finals_locked_before_holdout=True,source_weight_selection=False,threshold_search=False),
        diagnostic=dict(synthetic_groups=64,seed=90317,split='diagnostic',family='arch_spiral versus arc/hook/gap/wavy; source pretraining may have evaluated this family',
            timing='Only after all9finals locked. Both control/new final models, no updates or selection. Report4-anchor retrieval and similarity, not aurora F1 or independent morphology generalization.'),
        budget=dict(formal_new_updates=5400,formal_real_presentations=21600,extra_synthetic_presentations=21600,checkpoint_steps=[200,400,600],
            checkpoint_format='exact_nonencoder_delta_v1; preserve all nonencoder tensors, optimizer/RNG/history. Reconstruct unchanged frozenencoder from signed common source and strict-load the complete state; full reconstructed state SHA must agree.',
            final='fixed final600 bytecopy, no best selection',preflight_synthetic_optimizer_calls_max=12,
            free_storage_floor_GiB=1.5,new_disk_budget_GiB=1.25,no_unlimited_search=True,no_automatic_retrain_controls=True,
            equal_optimizer_steps_but_more_synthetic_compute=True),
        interpretation='Historical39/45/28dates repeatedly developed. The comparison tests this auxiliary-learning package and extra synthetic compute, not isolated proof of global-turn causality or innovation. Three shared-source fine-tuning repeats, not independent pretraining or new physical events. Positive-image FP is not deployment-negative performance.',
        independent_P1=False,independent_P2=False,
        references=[dict(url='https://proceedings.mlr.press/v119/chen20j.html',use='Established contrastive pair learning principle; this is not a claim to reproduce SimCLR or invent contrastive learning.'),
                    dict(url='https://docs.pytorch.org/docs/2.5/generated/torch.nn.functional.grid_sample.html',use='Pixel convention; deployed local2.5.1 documentation/code and deterministic CPU checks control this implementation.')])
    immutable(ROOT/'protocol.json',protocol)
    p=ROOT/'data/legacy39.json';p.parent.mkdir(parents=True,exist_ok=True)
    if not p.exists():p.write_bytes((PARENT/'data/legacy39.json').read_bytes())
    assert sha(p)==sha(PARENT/'data/legacy39.json')
    immutable(ROOT/'data/authorization.json',dict(user_approved_shape_learning=True,historical39_authorization=entry(PARENT/'data/authorization_reference.json'),
        no_new_permission_needed_for_same_GPU_and_grouped_CV=True,original_data_or_old_experiment_changes=False,predecessor=entry(STAGE1/'review/local_stage_acceptance.json')))
    pairs=[]
    for seed in SEEDS:
        for step in range(1,601):
            pair=make_pair(seed,step)
            pairs.append(dict(seed=seed,step=step,image_sha256=pair['image_sha256'],grid_sha256=pair['grid_sha256'],metadata_sha256=pair['metadata_sha256'],families=pair['metadata']['families']))
    immutable(ROOT/'data/pair_manifest.json',dict(records=pairs,count=1800,images=7200,formal_presentations_in3folds=21600))
    pi={(p['seed'],p['step']):p for p in pairs}
    controls=[];rr=records();index=base.cache_index()
    for fold in range(3):
        training=[r for r in rr if r['fold']!=fold]
        for seed in SEEDS:
            lockpath=PARENT/f'results/runs/fold_{fold}/seed_{seed}/final_lock.json';lock=read(lockpath)
            assert digest(lock['payload'])==lock['payload_sha256']
            final=lock['payload']['final'];verify(final);cp=torch.load(final['path'],map_location='cpu',weights_only=False)
            assert cp['completed_optimizer_steps']==600 and cp['source_sha256']==base.SOURCE_SHA
            plans=[]
            for step,h in enumerate(cp['history'],1):
                chosen=base.engine.batch_records(training,seed,step,4);ids=[r['id'] for r in chosen]
                assert ids==h['sample_ids'] and h['aux_cache_sha256']==index[(seed,step)]['sha256']
                plans.append(dict(fold=fold,seed=seed,step=step,sample_ids=ids,aux_cache_sha256=h['aux_cache_sha256'],pair=pi[(seed,step)]))
            planpath=ROOT/f'data/plans/fold_{fold}_seed_{seed}.json';immutable(planpath,dict(plans=plans,fold=fold,seed=seed,control_final_sha256=final['sha256']))
            controls.append(dict(fold=fold,seed=seed,final=final,final_lock=entry(lockpath),evaluation_receipt=entry(PARENT/f'results/runs/fold_{fold}/seed_{seed}/evaluation/complete.json'),
                plan=entry(planpath),initial_model_state_sha256=cp['initial_model_state_sha256'],encoder_sha256=cp['encoder_sha256']))
            del cp
    immutable(ROOT/'data/control_references.json',dict(runs=controls,oof_records=entry(PARENT/'results/oof_records.json'),summary=entry(PARENT/'results/summary.json')))
    # Same preselected four cases as stage1, avoiding any outcome-based new case choice.
    immutable(ROOT/'data/case_selection.json',dict(read(STAGE1/'data/case_selection.json'),inherited_preselection=entry(STAGE1/'data/case_selection.json')))
    diagnostic=[]
    for step in range(1,65):
        p=make_pair(90317,step,'diagnostic');diagnostic.append(dict(seed=90317,step=step,image_sha256=p['image_sha256'],grid_sha256=p['grid_sha256'],metadata_sha256=p['metadata_sha256']))
    immutable(ROOT/'data/diagnostic_manifest.json',dict(records=diagnostic,count=64,used_for_training=False,used_for_selection=False))
    status('prepared_pending_preflight',paired_runs=9,paired_step_plans=5400,unique_shape_groups=1800,source_sha256=base.SOURCE_SHA)

def bind():
    pre=read(ROOT/'review/preflight.json');assert pre['status']=='PASS' and pre['real_optimizer_calls']==0
    for x in pre['code_and_protocol']:verify(x)
    visual=read(ROOT/'data/pair_visual_acceptance.json');assert visual['actually_opened'] and visual['status']=='PASS'
    verify(visual['image'])
    parent=read(STAGE1/'results/binding.json');assert digest(parent['payload'])==parent['payload_sha256']
    assert sha(STAGE1/'results/binding.json')=='8fdd165da1eca163c7fd0f7c6f982466dfc1520339e42ad815d8d4d49fa2e67a'
    all_entries=parent['payload']['dependencies']+[entry(STAGE1/'results/binding.json'),entry(STAGE1/'review/local_stage_acceptance.json'),entry(GENERATOR),entry(STAGE1/'data/case_selection.json'),visual['image'],pre['resume']['checkpoint']]
    controls=read(ROOT/'data/control_references.json');all_entries += [controls['oof_records'],controls['summary']]
    for r in controls['runs']:all_entries += [r['final'],r['final_lock'],r['evaluation_receipt']]+read(r['evaluation_receipt']['path'])['files']
    keyed={x['path']:x for x in all_entries}
    for x in keyed.values():verify(x)
    frozen=frozen_paths();require_space()
    payload=dict(root=str(ROOT),frozen_set=[str(p.relative_to(ROOT)) for p in frozen],files=[entry(p) for p in frozen],
        dependencies=list(sorted(keyed.values(),key=lambda x:x['path'])),source_sha256=base.SOURCE_SHA,
        environment=dict(python=sys.executable,torch=torch.__version__,numpy=np.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()),
        review='same-author executable local synthetic-only preflight, not independent P1',scope=SCOPE)
    print(json.dumps(dict(binding_sha256=commit(ROOT/'results/binding.json',payload),dependencies=len(keyed)),ensure_ascii=False),flush=True)

if __name__=='__main__':
    torch.set_num_threads(4)
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='bind':bind()
    elif sys.argv[1]=='verify':print(json.dumps(dict(status='PASS',binding_sha256=verify_binding())))
    else:raise ValueError('prepare/bind/verify')
