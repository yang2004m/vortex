"""CPU integrity audit; no accuracy acceptance implied."""
import argparse,json,math
from pathlib import Path
import numpy as np
from common import ROOT,read,write,sha,utc,verify,budget
def inputs(run):
    run=Path(run);verify(read(run/'source_binding.json'));prep=read(ROOT/'checks/preparation.json')
    for f,h in prep['owned_data_sha256'].items():assert sha(ROOT/'data'/f)==h,f
    bound={**read(ROOT/'data/input_binding.json'),**read(ROOT/'data/real_feature_binding.json')}
    for i,(p,h) in enumerate(bound.items()):
        assert sha(p)==h,'Changed reused input '+p
        if i%512==0:budget(run);print(f'INPUT SHA {i}/{len(bound)}',flush=True)
    write(run/'input_integrity.json',{'status':'PASS','utc':utc(),'files_verified':len(bound),'model_forwards':0,'updates':0})

def outputs(run,fixture=False):
    run=Path(run);verify(read(run/'source_binding.json'));assert read(run/'input_integrity.json')['status']=='PASS'
    c=read(run/'config.json');assert read(run/'gpu_preflight.json')['discarded_updates']==2
    if not fixture:
        for name in ['verify_inputs','gpu_preflight','original_init','C_init']:
            x=read(run/f'{name}_process_exit.json');assert x['exit_code']==0 and x['durable_wait']
    summaries={};pmap=None
    for arm in ['original_init','C_init']:
        p=run/arm;s=read(p/'summary.json');n=c['max_updates_per_arm'];ct=s['counts'];assert s['status']=='completed'
        assert ct['attempts_started']==ct['attempts_completed']==ct['optimization_updates']==n
        assert ct['amp_skips']==ct['new_encoder_forwards']==0 and s['frozen_before']==s['frozen_after'] and s['trainable_parameters']==1154
        assert s['real_boxes_used'] is False;ev=[json.loads(x) for x in (p/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len([x for x in ev if x['event']=='update_completed'])==n and ev[-1]['event']=='worker_exit' and ev[-1]['exit_code']==0
        history=read(p/'history.json');assert len(history)==c['epochs']+1
        best=max(history,key=lambda h:(h['real_validation_classification']['macro_f1'],-h['real_validation_bce'],-h['epoch']))
        assert best['epoch']==s['state']['selected_epoch']
        for prefix in ['initial','final','selected']:
            for name in ['synthetic_test','real_known','real_unboxed']:
                z=np.load(p/f'{prefix}_{name}_raw.npz');assert all(np.isfinite(z[k]).all() for k in z.files)
                met=read(p/f'{prefix}_{name}_metrics.json');assert met['threshold']==.5
                if name!='synthetic_test':assert met['localization_f1'] is None
                q=z['P'];assert np.array_equal(q,np.load(p/f'initial_{name}_raw.npz')['P'])
                if arm=='C_init':assert np.array_equal(q,np.load(run/'original_init'/f'initial_{name}_raw.npz')['P'])
        summaries[arm]=s
    a,b=summaries.values();assert a['sample_order_sha256']==b['sample_order_sha256'] and a['schedule_sha256']==b['schedule_sha256']
    assert a['frozen_before']==b['frozen_before']
    assert a['counts']['training_head_images']==b['counts']['training_head_images']
    paths={str(p.relative_to(run)):sha(p) for arm in summaries for p in (run/arm).iterdir() if p.is_file()}
    write(run/'integrity_audit.json',{'status':'PASS','utc':utc(),'fixture_only':fixture,'formal_updates':2*c['max_updates_per_arm'] if not fixture else 0,
        'discarded_preflight_updates':2,'new_encoder_forwards':0,'summaries':summaries,'outputs':paths,'accuracy_pass_not_asserted':True})
    print('MATCHED INITIALIZATION CPU AUDIT PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inputs','outputs']);p.add_argument('--run',required=True);a=p.parse_args();(inputs if a.stage=='inputs' else outputs)(a.run)
