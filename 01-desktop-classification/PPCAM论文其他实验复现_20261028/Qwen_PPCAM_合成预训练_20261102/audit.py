"""CPU audit saved optimizer, counts, dense maps, metrics and frozen source binding."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read,write,sha,verify_binding,utc
from metrics import evaluate,classification
def run(run,arm):
    run=Path(run);out=run/arm;c=read(ROOT/'config.json');verify_binding(read(run/'source_binding.json'))
    result=read(out/'summary.json');assert result['status']=='completed'
    j=[__import__('json').loads(s) for s in (out/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
    done=[x for x in j if x['event']=='update_completed'];starts=[x for x in j if x['event']=='batch_started']
    expected=__import__('math').ceil(1536/c['batch'])*c['source_epochs']+__import__('math').ceil(len([r for r in read(ROOT/'data/reuse_01/real.json')['rows'] if r['split']=='train'])/c['real_batch'])*c['real_epochs']
    assert len(done)==len(starts)==expected==result['state']['updates']==result['counts']['formal_optimization_updates']
    assert result['counts']['amp_skips']==0 and j[-1]['event']=='worker_exit' and j[-1]['exit_code']==0
    cp=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
    steps=[int(v['step']) for v in cp['optimizer']['state'].values() if 'step' in v]
    # Optimizer reset at real-stage transition is declared; inherited group frozen for two real passes.
    real_n=len([r for r in read(ROOT/'data/reuse_01/real.json')['rows'] if r['split']=='train'])
    perpass=__import__('math').ceil(real_n/c['real_batch']);realsteps=perpass*c['real_epochs']
    assert max(steps)==realsteps and min(steps)==realsteps-perpass*2
    assert cp['state']['updates']==expected and all(torch.isfinite(v).all() for v in cp['model'].values())
    source=read(ROOT/'data/reuse_01/synthetic.json')['rows'];test=[r for r in source if r['split']=='test']
    checks=[]
    for prefix in ['source_selected_test','final_synthetic_test','selected_synthetic_test']:
        raw=np.load(out/f'{prefix}_raw.npz',allow_pickle=False);metrics=read(out/f'{prefix}_metrics.json')
        measured=evaluate(raw['R'],test,metrics['threshold'])
        assert measured==metrics['localization'];assert np.isfinite(raw['R']).all()
        checks.append({'artifact':prefix,'f1':measured['f1'],'images':len(test)})
    for prefix in ['real_before_adaptation','final_real_known_development','selected_real_known_development']:
        assert read(out/f'{prefix}_metrics.json')['localization_f1'] is None
    write(out/'integrity_audit.json',{'utc':utc(),'status':'PASS','formal_updates':expected,'optimizer_real_stage_steps':[min(steps),max(steps)],
        'recomputed_saved_map_metrics':checks,'source_bindings_verified':True,'rng_present':all(k in cp for k in ['python_rng','numpy_rng','torch_rng','cuda_rng']),
        'real_localization_f1_reported':False,'visual_acceptance':'pending actual viewing; CPU audit is not semantic accuracy acceptance',
        'artifacts_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name not in ['integrity_audit.json']}})
    print('AUDIT PASS '+arm,flush=True)
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--arm',required=True);a=p.parse_args();run(a.run,a.arm)
