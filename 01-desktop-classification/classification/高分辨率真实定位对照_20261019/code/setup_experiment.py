"""Prepare immutable protocol and paired control histories; no model training."""
from pathlib import Path
import json
import sys
sys.dont_write_bytecode=True
import torch
from common import ROOT,BRIDGE,REPLAY,SEEDS,SOURCE_SHA,PARENT_BINDING_SHA,SCOPE,read,sha,entry,atomic_json,engine,records,base_protocol


def fixed(path,value):
    p=ROOT/path
    raw=(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')
    if p.exists():assert p.read_bytes()==raw,str(p)
    else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)


def main():
    assert sha(REPLAY/'results/binding.json')==PARENT_BINDING_SHA
    assert sha(ROOT/'snapshots/reference_replay.py')==sha(REPLAY/'code/replay_experiment.py')=='7eaa80d056970ade13a39e79cd32659155c6a4403ea61731ccb65a3964d4785e'
    rs=records();summary=read(REPLAY/'results/summary.json')
    assert summary['new_formal_updates']==5400 and len(summary['finals'])==9
    runs=[]
    for final in summary['finals']:
        assert sha(final['path'])==final['sha256']
        saved=torch.load(final['path'],map_location='cpu',weights_only=False)
        assert saved['completed_optimizer_steps']==600 and saved['source_sha256']==SOURCE_SHA
        train=[r for r in rs if r['fold']!=final['fold']]
        hh=[]
        for step,h in enumerate(saved['history'],1):
            expected=[r['id'] for r in engine.batch_records(train,final['seed'],step,4)]
            assert expected==h['sample_ids'] and step==h['step']
            hh.append(dict(step=step,sample_ids=expected,aux_cache_sha256=h['aux_cache_sha256']))
        runs.append(dict(fold=final['fold'],seed=final['seed'],final=final,
            initial_model_state_sha256=saved['initial_model_state_sha256'],
            encoder_sha256=saved['encoder_sha256'],paired_history=hh,
            final_lock=entry(Path(final['path']).parent.parent/'final_lock.json'),
            resume_index=entry(Path(final['path']).parent/'resume.json')))
        del saved
    fixed('data/control_references.json',dict(parent_binding_sha256=PARENT_BINDING_SHA,runs=runs,
        oof_records=entry(REPLAY/'results/oof_records.json'),summary=entry(REPLAY/'results/summary.json'),
        control_arm='geometry_replay',requires_224_forward_and_update_compatibility=True))
    source=next(a for a in base_protocol()['arms'] if a['name']=='geometry_pretrained')
    protocol=dict(schema_version=1,name='448-resolution adaptation versus frozen224 geometry replay',
        hypothesis='More native image detail and a finer output grid may improve true real-target recall without increasing false detections.',
        scope=SCOPE,user_authorization='User explicitly accepted this improvement sequence and had authorized GPU training; historical39 grouped CV reuse remains authorized.',
        source=dict(path=source['checkpoint'],sha256=SOURCE_SHA),parent_binding_sha256=PARENT_BINDING_SHA,
        formal_arms=['geometry_replay224_reused','geometry_replay448'],folds=3,seeds=list(SEEDS),
        real_input_sizes=[224,448],source_and_aux_reference_size=224,
        output_stride=4,output_grids=[56,112],dino_token_grids=[16,32],
        wh_units='At both resolutions, wh tensor is in224-reference pixels. Decode multiplies wh by input_size/224; loss targets use the same reference units.',
        focal_negative_density='Keep positive focal term per-object. Scale negative numerator by (56/output_grid)^2:1 at224 and0.25 at448, avoiding fourfold background-pressure solely from denser queries.',
        peak_neighborhood='Maxpool3 at224, maxpool5 at448; same relative-image radius. Top10 and IoU NMS0.30 unchanged.',
        interpretation='Resolution adaptation includes necessary coordinate/grid/negative-density/peak-window conventions. Not evidence isolating higher input pixels alone from those conventions.',
        steps=600,real_batch=4,real_microbatch=2,aux_batch=2,aux_microbatch=2,
        optimizer='AdamW',learning_rate=.0001,weight_decay=.01,geometry_weight=1.,encoder_frozen=True,
        precision='float32; no AMP or gradient clipping; deterministic algorithms; 4CPU threads',augmentation='none',
        objective='full-real-batch normalized center focal +10*wh L1/224reference +offset smoothL1 +same balanced synthetic curve BCE/valid axial loss; no synthetic detection loss',
        controls=dict(reused=9,required_224_compatibility='Exact224 forward and two consecutive optimizer updates equal the frozen reference; source/initial state, all5400sample orders and cache SHAs also equal.',
            automatic_retrain_on_compatibility_failure=False),
        selection=dict(checkpoint='fixed final600',score_threshold=.3,nms_iou=.3,topk=10,strict_iou=.5,
            supplementary_strict_ious=[.1,.2,.3,.4,.5,.6,.7,.75,.8,.9],center_inside_gt='supplementary approximate-localization criterion; not box-IoU F1',
            threshold_search=False,checkpoint_selection=False,all9_new_finals_locked_before_new_real_inference=True),
        budget=dict(formal_new_models=9,formal_new_updates=5400,control_models_reused=9,
            synthetic_only_preflight_optimizer_calls_maximum=20,formal_actual_real_image_presentations=21600,
            equal_optimizer_updates=True,equal_real_image_order=True,equal_FLOPs=False,
            no_automatic_seed_search=True,no_automatic_local_verifier_or_extra_training=True),
        evaluation=dict(real='Per-seed pool39OOF images/45GT; never averagefoldF1 as pooledF1',
            retention='Same256 held-out synthetic arch_spiral cases at224 after all finals locked; diagnostic only',
            real_negative_evaluation=False,geometry_targets_on_real=False,
            case_selection='Hash-preselect4cases before training; report both224/448 under identical views after all finals lock',
            final_independent_reviewer=False,independent_review_status='Not yet assigned; local executable checks do not count as independent P1/P2'),
        frozen_local_paths=['code','snapshots','data','protocol.json','实验说明.md','review/后续检查说明.md','review/preflight.json'],
        immutable_prior_experiments=True,checkpoints='signed100-step resume transactions, final600 byte-copied from step600; strict reload; no deletion of unknown partial files')
    fixed('protocol.json',protocol)
    case_ids=sorted(rs,key=lambda r:sha(Path(r['path'])))[:4]
    fixed('data/preselected_cases.json',dict(selection='Four smallest original-image SHA256 values, fixed before any448 results',seed=2026,
        records=[dict(id=r['id'],fold=r['fold'],image_sha256=r['sha256'],group_id=r['group_id']) for r in case_ids]))
    auth=BRIDGE/'review/legacy39_authorization.json'
    fixed('data/authorization_reference.json',dict(authorization_file=entry(auth),
        latest_instruction='可以可以，你的建议非常好，就按照这样的思路进行',
        interpretation='Proceed with bounded high-resolution stage first; preserve previous results and later inspect remaining misses before a separate local-confirmation protocol.'))
    print('Prepared9paired control histories/5400paired sample lists and fixed448 protocol; no training.')


if __name__=='__main__':main()
