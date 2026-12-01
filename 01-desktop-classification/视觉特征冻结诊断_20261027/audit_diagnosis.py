"""CPU-only local arithmetic/integrity checks. No model load or optimizer."""
from pathlib import Path
import sys, json, csv, hashlib, math
sys.stdout.reconfigure(encoding='utf-8')
import numpy as np
R=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def csvout(p,x):
    with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(x[0]));w.writeheader();w.writerows(x)
def unit(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)
def auc(y,s):
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    d=s[pos,None]-s[None,neg]
    return float(((d>0)+.5*(d==0)).mean())
rows=read(R/'regions.json');images=read(R/'images.json');receipt=read(R/'extraction_receipt.json')
assert receipt['state']=='PASS' and receipt['visual_calls_started']==receipt['visual_calls_completed']==414
assert receipt['visual_state_sha_before']==receipt['visual_state_sha_after']
assert receipt['Qwen_optimizer_updates']==receipt['language_forwards']==receipt['generation_calls']==0
assert read(R/'extract_process_exit.json')['exit_code']==0 and read(R/'analyze_process_exit.json')['exit_code']==0
events=[json.loads(l) for l in (R/'events.jsonl').read_text(encoding='utf-8').splitlines()]
starts=[e for e in events if e['event']=='visual_start'];ends=[e for e in events if e['event']=='visual_done'];repeat=[e for e in events if e['event']=='repeat_verified']
assert len(starts)==414 and len(ends)==413 and len(repeat)==1
assert [e['n'] for e in starts]==list(range(1,415))
assert len({(e['id'],e['variant']) for e in ends})==413
for e in receipt['feature_files']:
    assert sha(R/e['path'])==e['sha256']
    z=np.load(R/e['path']);assert np.isfinite(z['features']).all()
tr={d for r in images if r['split']=='train' for d in r['dates']};dv={d for r in images if r['split']=='development' for d in r['dates']};assert not tr&dv
assert len(rows)==442 and sum(r['kind']=='human_prediction' for r in rows)==48
dev=np.array([j for j,r in enumerate(rows) if r['split']=='development' and r['kind']!='human_prediction'])
train=np.array([j for j,r in enumerate(rows) if r['split']=='train' and r['kind']!='human_prediction'])
assert len(train)==330 and len(dev)==64
scores=list(csv.DictReader((R/'readout_development_scores.csv').open(encoding='utf-8-sig')))
assert [r['key'] for r in scores]==[rows[j]['key'] for j in dev]
y=np.array([int(r['reference_positive']) for r in scores])
checks=[]
for a in read(R/'analysis_summary.json')['probe_results']:
    score=np.array([float(r[a['stage']]) for r in scores]);v=auc(y,score)
    assert abs(v-a['development_AUROC'])<1e-12
    checks.append(dict(stage=a['stage'],NumPy_pairwise_AUROC=v,library_AUROC=a['development_AUROC'],match=True))
# Boundary pooling sensitivity, same stage/space. This is NOT semantic accuracy.
geometry=[]
for s in ['pre6','pre12','pre18','pre24']:
    z=np.load(R/'features'/f'base_{s}.npz');n=np.load(R/'features'/f'base_{s}_native28.npz')
    assert np.array_equal(z['indices'],n['indices'])
    cos=(unit(z['features'].astype(float))*unit(n['features'].astype(float))).sum(axis=1)
    for j,r in enumerate(rows):
        geometry.append(dict(stage=s,key=r['key'],image_id=r['image_id'],kind=r['kind'],human_judgment=r['human_judgment'],
            native28_vs_mean14_ROI_cosine=float(cos[j]),interpretation='pooling boundary sensitivity only'))
csvout(R/'native28_vs_14_pooling.csv',geometry)
# Recompute every saved brightness similarity without sklearn.
saved=list(csv.DictReader((R/'brightness_stability.csv').open(encoding='utf-8-sig')))
keymap={r['key']:j for j,r in enumerate(rows)};lookup={}
for s in ['pre6','pre12','pre18','pre24','post6','post12','post18','post24']:
    base=np.load(R/'features'/f'base_{s}.npz')['features'].astype(float)
    for g in [.8,1.2]:
        z=np.load(R/'features'/f'gamma{g}_{s}.npz');cos=(unit(base[z['indices']])*unit(z['features'].astype(float))).sum(axis=1)
        for j,v in zip(z['indices'],cos):lookup[(s,g,rows[j]['key'])]=float(v)
assert len(lookup)==len(saved)==1792
assert max(abs(lookup[(r['stage'],float(r['gamma']),r['key'])]-float(r['cosine'])) for r in saved)<1e-12
geom=list(csv.DictReader((R/'region_geometry.csv').open(encoding='utf-8-sig')))
assert len(geom)==442
for row in geom:
    b=rows[keymap[row['key']]]['box'];area=(b[2]-b[0])*(b[3]-b[1]);assert abs(area-float(row['area']))<1e-8
total=sum(p.stat().st_size for p in R.rglob('*') if p.is_file());assert total<1024**3
out=dict(state='PASS',scope='Same-author local integrity/arithmetic verification, not an independent review or scientific validity certification',
    started_visual_forwards=414,completed_visual_forwards=414,normal_records=413,repeat_fixture=1,
    Qwen_updates=0,language_forwards=0,generation_calls=0,CPU_probe_fits=12,
    probe_parameters=dict(frozen_feature_arms=33,geometry_only=5,geometry_brightness_edges=13),
    no_detection_F1=True,no_automatic_detection_correctness=True,date_overlap=[],
    feature_file_SHA_pass=True,finite_arrays=True,NumPy_pairwise_AUROC_checks=checks,
    recomputed_brightness_values=len(saved),geometry_rows=442,output_bytes=total,
    native28_pooling_supplement='Descriptive CPU computation after freeze; no new probe fits or Qwen forwards',
    script_sha256=sha(__file__),frozen_binding_sha256=sha(R/'freeze.json'))
dump(R/'diagnostic_integrity_audit.json',out)
print(json.dumps(out,ensure_ascii=False,indent=2))
