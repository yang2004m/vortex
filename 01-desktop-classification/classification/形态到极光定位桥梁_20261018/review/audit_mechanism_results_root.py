"""Independent saved-result audit; stdlib only, no model import or inference."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import datetime
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/mechanism_diagnostic/v2'
cache={}


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def sha(p):
    p=Path(p)
    if str(p) not in cache:
        cache[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    return cache[str(p)]


def iou(a,b):
    if isinstance(a,dict): a=[a[k] for k in ('x1','y1','x2','y2')]
    n=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    d=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-n
    return n/d if d>0 else 0.


def independent_dp(matrix,gt_count):
    # State: used GT bitset -> (maximum cardinality, maximum summed IoU).
    states={0:(0,0.)}
    for row in matrix:
        next_states=dict(states)
        for mask,score in states.items():
            for g,val in enumerate(row):
                if val>.5 and not (mask>>g)&1:
                    new=mask|(1<<g); candidate=(score[0]+1,score[1]+val)
                    next_states[new]=max(next_states.get(new,(-1,-1.)),candidate)
        states=next_states
    return max(states.values())[0]


def close_arrays(a,b,tol):
    if isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b)
        for x,y in zip(a,b): close_arrays(x,y,tol)
    else:
        assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<=tol


def main():
    # Explicit independent boundary and competition fixtures.
    assert independent_dp([[.5,.7],[.8,.1]],2)==2
    assert independent_dp([[.5]],1)==0
    assert independent_dp([[.9,.8]],2)==1
    assert independent_dp([],1)==0
    protocol=read(ROOT/'review/mechanism_protocol_v2.json')
    summary=read(RUN/'summary.json')
    assert summary['status']=='complete' and summary['records']==702 and summary['optimizer_updates']==0
    assert summary['normal_reproduction_all_passed'] and summary['models']==18
    assert summary['mechanism_protocol_sha256']==sha(ROOT/'review/mechanism_protocol_v2.json')
    assert summary['mechanism_script_sha256']==sha(ROOT/'review/mechanism_diagnostic.py')
    for f in read(RUN/'complete.json')['files']+protocol['dependency_files']:
        assert sha(f['path'])==f['sha256'], 'Signed mechanism dependency/output changed'
    rows=read(RUN/'records.json')['records']
    expected={(s,a,r['id'],v) for s in (26,42,2026) for a in ('box_pretrained','geometry_pretrained')
              for r in read(ROOT/'data/legacy39.json')['records'] for v in ('normal','zero','permute')}
    assert len(rows)==702 and {(r['seed'],r['arm'],r['id'],r['variant']) for r in rows}==expected
    sums=defaultdict(Counter); shared={}; normal_checks=0
    for r in rows:
        gt=r['ground_truth_boxes_native'];pred=r['predictions_native']
        original_file=r['original_normal_record']
        assert sha(original_file['path'])==original_file['sha256']
        original=read(original_file['path'])
        for field in ('id','arm','image_sha256','width','height','group_id','ground_truth_boxes_native','final_sha256','source_sha256'):
            assert r[field]==original[field], 'Normal source or label identity differs'
        for p in pred:
            assert all(math.isfinite(p[k]) for k in ('x1','y1','x2','y2','score'))
            assert 0<=p['x1']<p['x2']<=r['width'] and 0<=p['y1']<p['y2']<=r['height']
            assert .3<=p['score']<=1
        matrix=[[iou(p,g) for g in gt] for p in pred]
        close_arrays(matrix,r['iou_matrix'],1e-8)
        tp=independent_dp(matrix,len(gt)); counts=dict(tp=tp,fp=len(pred)-tp,fn=len(gt)-tp,gt_count=len(gt))
        for k,n in counts.items(): assert r[k]==n
        key=(r['seed'],r['arm'],r['variant']);sums[key].update(counts);sums[key]['images']+=1
        upstream_key=(r['seed'],r['arm'],r['id'])
        h=r['intervention'];assert h['input_shape']==[1,3,56,56] and h['variant']==r['variant']
        if upstream_key in shared: assert shared[upstream_key]==h['input_sha256']
        shared[upstream_key]=h['input_sha256']
        if r['variant']=='zero': assert h['intervened_channel_mean']==[0.,0.,0.]
        if r['variant']=='permute': close_arrays(h['input_channel_mean'],h['intervened_channel_mean'],1e-6)
        if r['variant']=='normal':
            assert h['input_sha256']==h['intervened_input_sha256']
            tol=protocol['normal_reproduction_tolerance'];keys=('x1','y1','x2','y2')
            close_arrays([[p[k] for k in keys] for p in pred],[[p[k] for k in keys] for p in original['predictions_native']],tol['coordinates_atol'])
            close_arrays([p['score'] for p in pred],[p['score'] for p in original['predictions_native']],tol['score_atol'])
            close_arrays(matrix,original['iou_matrix'],tol['iou_atol'])
            for k,n in counts.items(): assert original[k]==n
            normal_checks+=1
    recomputed=[]
    for key,c in sorted(sums.items()):
        assert c['images']==39 and c['gt_count']==45
        f1=2*c['tp']/(2*c['tp']+c['fp']+c['fn'])
        target=next(r for r in summary['seed_variant_metrics'] if (r['seed'],r['arm'],r['variant'])==key)
        for k,n in c.items(): assert target[k]==n
        assert math.isclose(f1,target['f1'],abs_tol=1e-12)
        recomputed.append(dict(seed=key[0],arm=key[1],variant=key[2],**c,f1=f1))
    states=summary['model_state_checks'];assert len(states)==18
    for r in states: assert r['unchanged'] and r['model_state_sha256_before']==r['model_state_sha256_after']
    for filename,n in [('source.csv',702),('seed_variant_metrics.csv',18)]:
        with (RUN/filename).open(encoding='utf-8-sig',newline='') as f: assert len(list(csv.DictReader(f)))==n
    assert normal_checks==234 and len(shared)==234
    out=dict(status='PASS',audited_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        method='Independent stdlib native-IoU plus GT-bitmask dynamic programming, not engine matcher; archived results only',
        scope='Fixed-weight functional sensitivity on historically inspected39 positive images; no causal, semantic, or physical vorticity proof',
        actual_results_audited=True,records_checked=702,normal_reproductions_checked=234,
        models_unchanged_checked=18,metric_cells_checked=18,seed_variant_metrics_recomputed=recomputed,
        no_model_import=True,no_new_inference=True,no_training=True,no_gpu=True,
        inputs=[dict(path=p,sha256=s) for p,s in sorted(cache.items())],
        script=dict(path=str(Path(__file__)),sha256=sha(__file__)),
        limitations=['No raw adapter tensors saved, so channel-mean/permutation metadata are consistency checks, not a replay of hooks',
                     'No new full model forward pass performed by this audit',
                     'Zero and permutation may beOOD; decoded-feature bypass remains',
                     'Reported18 model-state hashes are checked for consistency; checkpoint strict reload audited separately'])
    (ROOT/'review/mechanism_result_audit.json').write_text(json.dumps(out,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'status':'PASS','records':702,'normal_checks':234,'metric_cells':18}))


if __name__=='__main__':main()
