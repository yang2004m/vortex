import argparse,collections,json
from pathlib import Path
import torch
from .common import ROOT,read,write,utc,sha
from .data import Bank,prototype_bank
from .model import MorphologyModel
from .evaluate import evaluate

def export_run(run,assets=None):
    run=Path(run);suite=read(run/'suite.json');bank=Bank(assets,'cuda','auto',include_target=True);exports=run/'exports';exports.mkdir(exist_ok=False)
    counts=collections.Counter();summary=[]
    for job in suite['jobs']:
        c=job['config'];jp=run/'jobs'/job['id'];r=read(jp/'training_receipt.json');assert r['status']=='PASS' and not r['fixture_only']
        p,g=prototype_bank(c['bank']);model=MorphologyModel(c,p,g,job['seed']).cuda()
        for stage in ['source_final','final'] if c['export_source'] else ['final']:
            path=jp/f'{stage}.pt';assert sha(path)==read(jp/f'{stage}_receipt.json')['sha256']
            cp=torch.load(path,map_location='cuda:0',weights_only=False);assert cp['job']==job and cp['input_binding']==read(run/'inputs.json')
            model.load_state_dict(cp['model'],strict=True)
            for name,domain,split in [('synthetic_test','synthetic','test'),('real_test','real','test_unboxed'),('target','target','display')]:
                ids=bank.ids(domain,split)
                if domain=='target':ids=__import__('numpy').array([x['index'] for x in bank.rows if x['domain']=='target'])
                folder=exports/job['id']/stage;folder.mkdir(parents=True,exist_ok=True)
                stats=evaluate(model,bank,ids,c,counts,'inference',folder/name,run)
                summary.append(dict(job=job['id'],method=job['method'],seed=job['seed'],stage=stage,dataset=name,statistics=stats))
                print(f'EXPORT {job["id"]} {stage} {name}: {len(ids)} images',flush=True)
        del model;torch.cuda.empty_cache()
    assert counts['inference_head_started']==counts['inference_head_completed']
    r=dict(status='PASS',utc=utc(),optimizer_updates=0,counts=dict(counts),summary=summary,real_localization_metrics=False,
           target_scope='Display-only; unknown image labels remain unknown; no automatic final truth annotation.')
    write(exports/'completion_receipt.json',r);return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--assets-root');a=p.parse_args();r=export_run(a.run,a.assets_root);print(json.dumps({'status':r['status'],'counts':r['counts']},ensure_ascii=False))
