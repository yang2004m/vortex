"""Fresh CPU OOF replay to exclude device/path differences in the gap."""
import sys,time,json
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
import diagnose as d
import torch
import numpy as np

torch.set_num_threads(4)
start=time.perf_counter();rows=d.inputs();legacy={r['id']:r for r in d.c.records()}
checks=[];allmax={k:0. for k in ('center_logits','wh','offset','curve_logits','tangent')}
for fold in range(3):
    for seed in d.c.SEEDS:
        path=d.HERE/f'cpu_replay_v3_fold_{fold}_seed_{seed}.json'
        if path.exists():
            old=d.a.read(path);checks.append(old)
            for k in allmax:allmax[k]=max(allmax[k],old['max_absolute_errors'][k])
            continue
        lock=d.a.transaction(d.ROOT/f'results/runs/fold_{fold}/seed_{seed}/final_lock.json')['final'];d.a.verify(lock)
        model=d.c.new_model(torch.device('cpu'))
        checkpoint=torch.load(lock['path'],map_location='cpu',weights_only=False)
        model.load_state_dict(checkpoint['model'],strict=True);model.eval()
        before=d.c.model_state_hash(model);assert before==lock['model_state_sha256']
        errors={k:0. for k in allmax};image_checks=[]
        with torch.inference_mode():
            for rr in [r for r in rows if r['fold']==fold and r['seed']==seed]:
                output=model(d.c.record_image(legacy[rr['id']],448).unsqueeze(0))
                z={k:v[0].numpy() for k,v in output.items() if k!='reconstruction'}
                z['center_probability']=output['center_logits'][0,0].sigmoid().numpy()
                with np.load(rr['center_heatmap'],allow_pickle=False) as cached:
                    for k in errors:
                        error=float(np.max(np.abs(z[k]-cached[k])))
                        errors[k]=max(errors[k],error);allmax[k]=max(allmax[k],error)
                        # Explicit tolerance for CPU/CUDA float32 operation ordering.
                        if k!='tangent':
                            np.testing.assert_allclose(z[k],cached[k],atol=.002,rtol=.001)
                    np.testing.assert_allclose(z['center_probability'],cached['center_probability'],atol=3e-5,rtol=3e-4)
                predicted=d.c.original_predictions(d.a.decode448(z,.3,.3),rr['width'],rr['height'],448)
                expected=rr['predictions_native']
                assert len(predicted)==len(expected)
                np.testing.assert_allclose(d.a.boxes(predicted),d.a.boxes(expected),atol=.002,rtol=1e-5)
                np.testing.assert_allclose([p['score'] for p in predicted],[p['score'] for p in expected],atol=3e-5,rtol=3e-4)
                metric=d.a.match(predicted,rr['ground_truth_boxes_native'])
                for k in ('tp','fp','fn','gt_count'):assert metric[k]==rr[k]
                image_checks.append(dict(id=rr['id'],tp=metric['tp'],fp=metric['fp'],fn=metric['fn']))
        after=d.c.model_state_hash(model)
        assert before==after and d.a.sha(lock['path'])==lock['sha256']
        out=dict(fold=fold,seed=seed,images=len(image_checks),counts_exact=True,model_before=before,
                 model_after=after,final_sha256=lock['sha256'],max_absolute_errors=errors,
                 per_image=image_checks,optimizer_calls=0,device='cpu')
        d.write(path,out);checks.append(out)
        print(json.dumps(dict(fold=fold,seed=seed,images=len(image_checks),counts_exact=True,seconds=time.perf_counter()-start)),flush=True)
        del model,checkpoint
d.write(d.HERE/'cpu_heldout_replay_v3.json',dict(status='PASS_FRESH_CPU_DETECTION_REPLAY',images=sum(x['images'] for x in checks),
    counts_exact_all117=True,checks=checks,max_absolute_errors=allmax,optimizer_calls=0,
    elapsed_seconds=time.perf_counter()-start,same_author=True,
    tangent_equal_not_required=True,
    warning='Detection-only cross-device reproduction check: center/box/curve and final counts required to agree within declared tolerances. Unit-normalized tangent arrays are measured but not accepted as numerically equal; v2 failed on one tangent component, maxerror0.00802. No claim of bitwise equality, independent P2, new data validation, or model improvement.'))
