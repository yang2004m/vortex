"""Read-only reuse of user-approved synthetic corpus; isolate real parent dates before training."""
from pathlib import Path
import csv,re,collections
import numpy as np
from PIL import Image
from common import ROOT,PROJECT,read,write,sha,utc
SOURCE=PROJECT/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985'
PRIOR=PROJECT/'定位头V1_邻域回归对照_20261102/runs/20261102_172118_901984/qwen_v1'
def prepare(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);c=read(ROOT/'config.json');bound={}
    def add(p,expected=None):
        s=sha(p)
        if expected and s!=expected:raise RuntimeError('SHA mismatch '+str(p))
        bound[str(Path(p).resolve())]=s;return s
    p=SOURCE/'dataset/manifest.json';add(p,c['source_manifest_sha256']);m=read(p)
    fr=read(SOURCE/'qwen/feature_receipt.json');add(SOURCE/'qwen/feature_receipt.json');add(SOURCE/'qwen/encoder_receipt.json')
    assert fr['manifest_sha256']==sha(p) and fr['channels']==2560 and fr['forward_images']==2304
    rows=[];seen_masks={};bygroup=collections.defaultdict(list)
    for r in m['rows']:
        r=dict(r);r['image']=str(SOURCE/'dataset'/r['image']);add(r['image'],r['image_sha256'])
        r['feature']=str(SOURCE/'qwen/features'/f"{r['id']}.npy");add(r['feature'],fr['sha256_by_image'][r['id']])
        a=np.load(r['feature'],mmap_mode='r',allow_pickle=False)
        assert a.shape==(2560,14,14) and a.dtype==np.float16 and np.isfinite(a).all()
        if r['mask']:
            r['mask']=str(SOURCE/'dataset'/r['mask'])
            if r['mask'] not in seen_masks:
                add(r['mask']);ms=np.asarray(Image.open(r['mask']));assert ms.shape==(440,440) and ms.max()>0
                seen_masks[r['mask']]=True
        r['scene_id']=r['group_id'];r['label']=int(r['present']);rows.append(r)
        bygroup[(r['group_id'],r['present'])].append(r)
    for same in bygroup.values():
        same.sort(key=lambda r:r['difficulty'])
        for i,r in enumerate(same):r['pair_id']=same[(i+1)%len(same)]['id'];assert r['boxes']==same[(i+1)%len(same)]['boxes']
    sets={s:{r['parent_group_id'] for r in rows if r['split']==s} for s in ['train','validation','test']}
    assert all(not sets[a]&sets[b] for a in sets for b in sets if a!=b)
    cp=PRIOR/'best.pt';add(cp);add(PRIOR/'summary.json');add(PRIOR/'initialization.json')
    write(out/'synthetic.json',{'rows':rows,'manifest_sha256':sha(p),'parent_split':{s:sorted(v) for s,v in sets.items()},
        'pair_meaning':'same geometry/presence, existing brightness+blur+haze variants; not isolated brightness-only intervention',
        'new_images':0,'new_synthetic_encoder_forwards':0,'limitation':'5 real design parents; 3train/1val/1test, not independent morphology expansion'})
    # Original parents only, never treat brightness/contrast siblings as independent.
    csvpath=PROJECT/'CAM/data/original_5475_manifest.csv';add(csvpath)
    original=list(csv.DictReader(csvpath.open(encoding='utf-8-sig')))
    orig=[r for r in original if r['variant']=='original'];assert len({r['original_frame'] for r in orig})==len(orig)
    scope=PROJECT/'review/automatic_annotation_321_20261101/scope_220';sp=scope/'data/manifest.json';add(sp);sm=read(sp)
    reserved={d for r in sm['records'] for d in r['dates']}
    for r in m['parent_source_records']:
        reserved.update(re.findall(r'N(\d{8})G',r['filename']))
    oldeval=SOURCE/'real_small_validation_20261102_144533/selection_manifest.json';add(oldeval)
    for r in read(oldeval)['records']:reserved.update(re.findall(r'N(\d{8})G',str(r)))
    dates=sorted({r['date'] for r in orig if r['date'] not in reserved},key=lambda d:sha_text('real-split26|'+d))
    assert len(dates)>=10
    nd=max(2,round(len(dates)*.15));nt=max(2,round(len(dates)*.15))
    role={d:('validation' if i<nd else 'test_unboxed' if i<nd+nt else 'train') for i,d in enumerate(dates)}
    real=[]
    for r in orig:
        if r['date'] not in role:continue
        add(r['source_path'],r['sha256'])
        real.append({'id':r['original_frame'],'image':r['source_path'],'image_sha256':r['sha256'],
            'date':r['date'],'split':role[r['date']],'label':int(r['class_label']),
            'feature':str(ROOT/'cache/real'/f"{r['original_frame']}.npy"),'boxes':[],
            'annotation':'image-level class only; no localization ground truth'})
    for split in ['train','validation','test_unboxed']:assert {r['label'] for r in real if r['split']==split}=={0,1}
    boxed=[]
    for r in sm['records']:
        revs=sorted((scope/'human_reviews'/r['id']).glob('revision_*.json'))
        if not revs:continue
        rp=revs[-1];v=read(rp)
        if v.get('status')!='approved_complete' or v.get('decision') not in ['target_present','no_target']:continue
        add(rp);add(r['image_path'],r['sha256']);boxes=[b['xyxy'] for b in v['boxes'] if b.get('certainty')=='clear']
        boxed.append({'id':r['id'],'image':r['image_path'],'image_sha256':r['sha256'],
            'feature':str(ROOT/'cache/real'/f"{r['id']}.npy"),'split':'known_box_development','boxes':boxes,
            'label':int(v['decision']=='target_present'),'date':r['dates'][0],
            'annotation':'known boxes only; prior omissions warning; localization F1 prohibited'})
    write(out/'real.json',{'rows':real,'known_box_development':boxed,'date_roles':role,'reserved_dates':sorted(reserved),
        'image_level_training_only':True,'physical_event_independence':False,'old_variants_excluded':len(original)-len(orig),
        'real_localization_f1':None,'real_localization_f1_reason':'complete independent target boxes not certified',
        'split_counts':dict(collections.Counter(r['split'] for r in real))})
    write(out/'input_binding.json',bound)
    write(out/'receipt.json',{'utc':utc(),'status':'CPU_INPUT_PASS','synthetic_images':len(rows),
        'synthetic_masks':len(seen_masks),'real_parent_images':len(real),'real_counts':dict(collections.Counter(r['split'] for r in real)),
        'known_box_development_images':len(boxed),'source_init':str(cp),'input_files_hashed':len(bound),
        'new_gpu_forwards':0,'new_optimization':0,'new_training_images':0})
    print(read(out/'receipt.json'),flush=True)
def sha_text(s):return __import__('hashlib').sha256(s.encode()).hexdigest()
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();prepare(a.out)
