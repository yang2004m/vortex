import argparse,json
from pathlib import Path
import numpy as np
from common import ROOT,read,write,sha,utc,verify,budget
def inputs(run):
    run=Path(run);verify(read(run/'source_binding.json'));prep=read(ROOT/'checks/preparation.json')
    for f,h in prep['owned_data_sha256'].items():assert sha(ROOT/'data'/f)==h,f
    allfiles={**read(ROOT/'data/input_binding.json'),**read(ROOT/'data/real_feature_binding.json')}
    for i,(p,h) in enumerate(allfiles.items()):
        assert sha(p)==h,'Changed source input '+p
        if i%512==0:budget(run);print(f'INPUT SHA {i}/{len(allfiles)}',flush=True)
    write(run/'input_integrity.json',{'status':'PASS','utc':utc(),'files_verified':len(allfiles),'gpu_work':False})
def outputs(run,fixture=False):
    run=Path(run);verify(read(run/'source_binding.json'));assert read(run/'input_integrity.json')['status']=='PASS';c=read(run/'config.json')
    assert read(run/'gpu_preflight.json')['discarded_updates']==2
    if not fixture:
        for label in ['verify_inputs','gpu_preflight',*c['arms']]:
            v=read(run/f'{label}_process_exit.json');assert v['exit_code']==0 and v['durable_wait']
    summaries={}
    for arm in c['arms']:
        p=run/arm;s=read(p/'summary.json');ct=s['counts'];n=c['source_updates']+c['real_updates']
        assert ct['attempts_started']==ct['attempts_completed']==ct['optimization_updates']==n
        assert ct['source_updates']==c['source_updates'] and ct['real_updates']==c['real_updates'] and ct['amp_skips']==ct['encoder_forwards']==0
        assert s['S_branch_exists'] is False and s['real_boxes_used_in_loss_or_selection'] is False
        events=[json.loads(l) for l in (p/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len([x for x in events if x['event']=='update_completed'])==n and events[-1]['event']=='worker_exit' and events[-1]['exit_code']==0
        hist=read(p/'history.json');assert len(hist)==c['source_epochs']+c['real_epochs']+1
        src=[x for x in hist if x['phase']=='source'];best=max(src,key=lambda x:(x['synthetic_validation']['f1'],x['synthetic_validation']['threshold'],-x['epoch']))
        assert best['epoch']==s['state']['source_selected_epoch'] and best['synthetic_validation']['threshold']==s['state']['threshold']
        real=[x for x in hist if x['phase']=='real'];best=min(real,key=lambda x:(x['real_validation']['selection_loss'],x['epoch']));assert best['epoch']==s['state']['real_selected_epoch']
        for prefix in ['source','selected','final']:
            for name in ['synthetic_test','real_known','real_unboxed']:
                raw=np.load(p/f'{prefix}_{name}_raw.npz');assert 'S' not in raw.files and 'R' not in raw.files and all(np.isfinite(raw[k]).all() for k in raw.files)
                met=read(p/f'{prefix}_{name}_metrics.json');assert met['threshold']==s['state']['threshold']
                if name!='synthetic_test':assert met['localization_f1'] is None
        for path,h in read(p/'feature_bindings.json').items():assert sha(path)==h
        summaries[arm]=s
    a,b=summaries.values();assert a['sample_order_sha256']==b['sample_order_sha256'] and a['schedule_sha256']==b['schedule_sha256']
    files={str(p.relative_to(run)):sha(p) for a in c['arms'] for p in (run/a).iterdir() if p.is_file()}
    write(run/'integrity_audit.json',{'status':'PASS','utc':utc(),'fixture_only':fixture,'formal_updates':0 if fixture else 2*(c['source_updates']+c['real_updates']),
        'encoder_forwards':0,'summaries':summaries,'outputs':files,'accuracy_pass_asserted':False,'001_md_auto_modified':False});print('NO-S CPU INTEGRITY PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['inputs','outputs']);p.add_argument('--run',required=True);a=p.parse_args();(inputs if a.stage=='inputs' else outputs)(a.run)
