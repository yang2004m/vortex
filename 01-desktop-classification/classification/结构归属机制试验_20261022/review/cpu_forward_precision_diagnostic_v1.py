"""Diagnose cross-device/batch-size floating point differences; no optimization."""
from pathlib import Path
import hashlib
import importlib.util
import json
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
torch.set_num_threads(2)
spec=importlib.util.spec_from_file_location('probe_model',ROOT/'code/model.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
data={}
for name in ('train','val','test','test_long','test_split','test_appearance'):
    with np.load(ROOT/'data'/f'{name}.npz',allow_pickle=False) as z:
        data[name]={k:z[k] for k in ('x','valid')}
rows=[]
for seed in (26,42,2026):
    for arm in ('A','B','C'):
        run=ROOT/'results/runs'/arm/f'seed_{seed}'
        checkpoint=torch.load(run/'final1000.pt',map_location='cpu',weights_only=False)
        model=module.GroupingTransformer().cpu().eval()
        model.load_state_dict(checkpoint['model'],strict=True)
        high=module.GroupingTransformer().cpu().double().eval()
        high.load_state_dict({k:v.double() for k,v in checkpoint['model'].items()},strict=True)
        with np.load(run/'test_predictions.npz',allow_pickle=False) as cached:
            for name,d in data.items():
                x=torch.from_numpy(d['x'][:16].copy());valid=torch.from_numpy(d['valid'][:16].copy())
                with torch.no_grad():
                    one=model(x[:1],valid[:1])
                    batch=model(x,valid)
                    double=high(x[:1].double(),valid[:1])
                z=cached[name+'__member_logits'][:1];p=cached[name+'__member_prob'][:1]
                c=cached[name+'__class_logits'][:1]
                result=dict(arm=arm,seed=seed,split=name)
                for label,pred in [('cpu_float32_batch1',one),('cpu_float32_batch16',batch),('cpu_float64_batch1',double)]:
                    zz=pred['member_logits'].numpy()[:1];pp=1./(1.+np.exp(-zz))
                    cc=pred['class_logits'].numpy()[:1]
                    mask=d['valid'][:1]
                    result[label]=dict(max_logit_error=float(np.max(abs(zz-z))),
                                       max_probability_error=float(np.max(abs(pp-p))),
                                       valid_member_decision_flips=int(np.sum(((pp>=.5)!=(p>=.5))&mask)),
                                       class_decision_flips=int(np.sum((cc>=0)!=(c>=0))),
                                       max_abs_reference_logit=float(np.max(abs(z))),
                                       nearest_probability_threshold=float(np.min(abs(p[mask]-.5))))
                result['cpu_batch1_vs_batch16_max_logit_difference']=float((one['member_logits']-batch['member_logits'][:1]).abs().max())
                rows.append(result)
result=dict(status='DIAGNOSTIC_COMPLETE_NOT_AN_ACCEPTANCE',optimizer_updates=0,
            script_sha256=sha(__file__),binding_sha256=sha(ROOT/'results/binding.json'),
            author_model_sha256=sha(ROOT/'code/model.py'),
            scope='First family in every split/final only; CPU float32 batch1/16 and float64 batch1 versus original CUDA float32 cache.',
            rows=rows)
dest=ROOT/'review/cpu_forward_precision_diagnostic_v1.json';assert not dest.exists()
dest.write_text(json.dumps(result,indent=2),encoding='utf-8')
for mode in ('cpu_float32_batch1','cpu_float32_batch16','cpu_float64_batch1'):
    print(mode,dict(max_logit_error=max(r[mode]['max_logit_error'] for r in rows),
                    max_probability_error=max(r[mode]['max_probability_error'] for r in rows),
                    member_decision_flips=sum(r[mode]['valid_member_decision_flips'] for r in rows),
                    class_decision_flips=sum(r[mode]['class_decision_flips'] for r in rows)))
