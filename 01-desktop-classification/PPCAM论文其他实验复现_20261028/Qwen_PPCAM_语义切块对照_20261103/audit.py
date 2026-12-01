"""CPU integrity verification, not a statement of localization correctness."""
import argparse,json,math
from pathlib import Path
from common import ROOT,OLD,PRIOR,read,write,sha,verify,utc

def audit(run):
    run=Path(run);verify(read(run/'source_binding.json'));inputs=read(run/'inputs.json');c=read(run/'config.json')
    assert sha(inputs['crop_manifest'])==inputs['crop_manifest_sha256']
    assert sha(OLD/'data/reuse_01/synthetic.json')==inputs['synthetic_manifest_sha256']
    assert sha(OLD/'data/reuse_01/real.json')==inputs['real_manifest_sha256']
    assert sha(PRIOR/'H/real_best.pt')==inputs['initial_checkpoint_sha256']
    cache=read(run/'cache_receipt.json');assert cache['status']=='PASS' and cache['updates']==0
    rows=read(inputs['crop_manifest'])['rows'];assert cache['image_forwards']==len(rows)
    for r in rows:assert sha(r['image'])==r['image_sha256']
    for p,h in cache['bindings'].items():assert sha(p)==h
    assert read(run/'gpu_preflight.json')['status']=='PASS'
    exits=['extract','gpu_preflight','baseline',*c['arms']]
    for label in exits:
        r=read(run/f'{label}_process_exit.json');assert r['exit_code']==0 and r['durable_wait']
    expected=c['epochs']*math.ceil(sum(r['split']=='train' for r in rows)/c['batch_size']);sums={};orders=[]
    for arm in ['baseline',*c['arms']]:
        out=run/arm;s=read(out/'summary.json');assert s['status']=='completed';cc=s['counts'];n=0 if arm=='baseline' else expected
        assert cc['optimization_updates']==cc['attempts_started']==cc['attempts_completed']==n
        assert cc['new_encoder_forwards']==cc['amp_skips']==0
        assert s['frozen_before']==s['frozen_after'] and s['trainable_parameters']==1154 and s['qwen_updates']==0
        assert s['real_boxes_used_in_loss_or_selection'] is False
        events=[json.loads(l) for l in (out/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
        assert len([e for e in events if e['event']=='update_completed'])==n
        assert events[-1]['event']=='worker_exit' and events[-1]['exit_code']==0
        if arm!='baseline':
            assert (out/'best.pt').is_file() and (out/'final.pt').is_file();orders.append(s['sample_order_sha256'])
        for p,h in read(out/'feature_bindings.json').items():assert sha(p)==h
        for key in ['real_known','real_unboxed','real_known_fixed05','real_unboxed_fixed05']:
            mm=read(out/f'{key}_metrics.json');assert mm['localization_f1'] is None
        sums[arm]=cc
    assert len(set(orders))==1,'Different paired-arm sample order'
    outputs={str(p.relative_to(run)):sha(p) for arm in ['baseline',*c['arms']] for p in (run/arm).iterdir() if p.is_file()}
    write(run/'integrity_audit.json',{'status':'PASS','utc':utc(),'counts':sums,'crop_encoder_images':cache['image_forwards'],
        'discarded_preflight_updates':read(run/'gpu_preflight.json')['discarded_updates'],
        'formal_updates':sum(s['optimization_updates'] for s in sums.values()),'outputs':outputs,
        'semantic_accuracy_review':'not asserted by integrity audit','known_real_annotations_incomplete':True})
    print('CPU INTEGRITY AUDIT PASS',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);audit(p.parse_args().run)
