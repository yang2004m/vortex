"""Read-only CPU integrity checks. PASS does not assert semantic correctness."""
import argparse,json,math
from pathlib import Path
from common import ROOT,OLD,PRIOR,CROP_RUN,read,write,sha,utc,verify,budget

def inputs(run):
    run=Path(run);verify(read(run/'source_binding.json'));receipt=read(run/'input_receipt.json')
    for p,key in [('source.json','source_manifest_sha256'),('input_binding.json','input_binding_sha256'),('real_feature_binding.json','real_feature_binding_sha256')]:assert sha(ROOT/'data'/p)==receipt[key]
    assert sha(PRIOR/'H/real_best.pt')==receipt['original_checkpoint_sha256']
    assert sha(OLD/'data/reuse_01/real.json')==receipt['real_manifest_sha256']
    bindings={**read(ROOT/'data/input_binding.json'),**read(ROOT/'data/real_feature_binding.json')}
    for i,(p,h) in enumerate(bindings.items()):
        assert sha(p)==h,'Changed input '+p
        if i%512==0:budget(run);print(f'INPUT SHA {i}/{len(bindings)}',flush=True)
    write(run/'input_integrity.json',{'status':'PASS','utc':utc(),'files_verified':len(bindings),'new_forwards':0,'new_updates':0})

def outputs(run):
    run=Path(run);verify(read(run/'source_binding.json'));assert read(run/'input_integrity.json')['status']=='PASS'
    c=read(run/'config.json');source=read(ROOT/'data/source.json')['rows'];expected=math.ceil(sum(r['split']=='train' for r in source)/c['batch_size'])*c['epochs'];assert expected==c['max_updates']
    assert read(run/'gpu_preflight.json')['status']=='PASS' and read(run/'gpu_preflight.json')['discarded_updates']==1
    for name in ['verify_inputs','gpu_preflight','baseline','C_mask']:
        r=read(run/f'{name}_process_exit.json');assert r['exit_code']==0 and r['durable_wait']
    summaries={}
    for arm in ['baseline','C_mask']:
        p=run/arm;s=read(p/'summary.json');counts=s['counts'];n=expected if arm=='C_mask' else 0
        assert s['status']=='completed' and counts['attempts_started']==counts['attempts_completed']==counts['optimization_updates']==n
        assert counts['amp_skips']==counts['new_encoder_forwards']==counts['new_real_training_images']==0
        assert s['trainable_parameters']==1154 and s['frozen_before']==s['frozen_after']
        assert s['real_boxes_used_in_training_or_selection'] is False
        events=[json.loads(l) for l in (p/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len([e for e in events if e['event']=='update_completed'])==n and events[-1]['event']=='worker_exit' and events[-1]['exit_code']==0
        if arm=='C_mask':
            hist=read(p/'history.json');assert len(hist)==c['epochs'];best=max(hist,key=lambda h:(h['validation_loc_fixed05']['f1'],-h['validation_spatial']['balanced_bce'],-h['epoch']))
            assert best['epoch']==s['state']['selected_epoch'] and (p/'best.pt').is_file() and (p/'final.pt').is_file()
        assert read(p/'threshold_policy.json')['primary']==.5
        for name in ['real_known','real_known_secondary','real_unboxed','real_unboxed_secondary']:assert read(p/f'{name}_metrics.json')['localization_f1'] is None
        for path,h in read(p/'feature_bindings.json').items():assert sha(path)==h
        summaries[arm]=s
    paths={str(p.relative_to(run)):sha(p) for a in ['baseline','C_mask'] for p in (run/a).iterdir() if p.is_file()}
    write(run/'integrity_audit.json',{'status':'PASS','utc':utc(),'formal_updates':expected,'discarded_preflight_updates':1,'new_encoder_forwards':0,
        'summaries':summaries,'outputs':paths,'accuracy_pass_not_asserted':True})
    print('C CPU INTEGRITY AUDIT PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inputs','outputs']);p.add_argument('--run',required=True);a=p.parse_args()
    (inputs if a.stage=='inputs' else outputs)(a.run)
