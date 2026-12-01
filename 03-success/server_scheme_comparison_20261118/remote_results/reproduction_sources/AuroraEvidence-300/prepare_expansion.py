"""Nested 300-image cohort; immutable 100-image validation/test cohorts."""
import json,random,re,copy,shutil,collections,math
from pathlib import Path
import numpy as np
from PIL import Image
from run import ROOT,SOURCE,SEED,sha,dump,clean_description,clean_explanation

def main():
    dest=ROOT/'data/manifest.json'
    if dest.exists():
        from run import prepare
        prepare();return
    oldroot=Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraEvidence-100')
    old=json.loads((oldroot/'data/manifest.json').read_text(encoding='utf-8'))
    train=copy.deepcopy(old['train']);val=copy.deepcopy(old['val']);test=copy.deepcopy(old['test'])
    reserved={x['day'] for x in val+test};reservedhash={x['image_sha256'] for x in val+test}
    used={x['image_sha256'] for x in train};usedids={x['id'] for x in train}
    rng=random.Random(SEED);added=[]
    for group,extra in [('002',180),('001',20)]:
        pool=[]
        for f in sorted((SOURCE/'output_evidence_v2/train'/group).glob('*.json')):
            if f.stem.endswith('_review') or group+'/'+f.stem in usedids:continue
            d=json.loads(f.read_text(encoding='utf-8-sig'));m=re.search(r'N(\d{8})G',d.get('image_file',''))
            image=SOURCE/'image/train'/group/d.get('image_file','')
            if not m or m[1] in reserved or not image.is_file():continue
            sh=sha(image)
            if sh in used or sh in reservedhash:continue
            with Image.open(image) as im:w,h=im.size
            regs=[]
            for r in d.get('model_regions',[]):
                b=np.array(r['bbox_xyxy_pixels'],dtype=float)/[w,h,w,h]
                if not (np.isfinite(b).all() and (b>=0).all() and (b<=1).all() and (b[2:]>b[:2]).all()):continue
                description=clean_description(r.get('description_en',''));explanation,removed=clean_explanation(r.get('explanation_en',''))
                if description:regs.append(dict(region_id=r['region_id'],box=b.tolist(),description=description,explanation=explanation,explanation_raw=r.get('explanation_en',''),removed_verdict_sentences=removed,explanation_fallback=not bool(explanation)))
            if regs:pool.append(dict(id=group+'/'+f.stem,group=group,day=m[1],image=str(image),annotation=str(f),image_sha256=sh,annotation_sha256=sha(f),size=[w,h],regions=regs,split='train'))
        # Prefer days not yet covered, then balance additional per-day counts.
        rng.shuffle(pool);chosen=[];counts=collections.Counter(x['day'] for x in train)
        while len(chosen)<extra:
            pool=[x for x in pool if x['image_sha256'] not in used]
            assert pool,'Insufficient eligible unique source images'
            best=min(range(len(pool)),key=lambda i:counts[pool[i]['day']]);x=pool.pop(best)
            chosen.append(x);used.add(x['image_sha256']);counts[x['day']]+=1
        train.extend(chosen);added.extend(chosen)
    splits=dict(train=train,val=val,test=test)
    assert collections.Counter(x['group'] for x in train)=={'002':270,'001':30}
    assert {x['id'] for x in old['train']} <= {x['id'] for x in train}
    for field in ['day','image_sha256']:
        for a,b in [('train','val'),('train','test'),('val','test')]:assert not ({x[field] for x in splits[a]}&{x[field] for x in splits[b]})
    for xs in splits.values():
        for x in xs:
            assert sha(x['image'])==x['image_sha256']
            assert sha(x['annotation'])==x['annotation_sha256'],'Original cohort input changed'
    dump(dest,splits)
    reused=0
    for xs in splits.values():
        for x in xs:
            filename=x['id'].replace('/','__')+'.npz';p=oldroot/'cache'/filename
            if p.exists():shutil.copy2(p,ROOT/'cache'/filename);reused+=1
    audit=dict(seed=SEED,images={k:len(v) for k,v in splits.items()},regions={k:sum(len(x['regions']) for x in v) for k,v in splits.items()},training_groups={'002':270,'001':30},days={k:len({x['day'] for x in v}) for k,v in splits.items()},class_labels_used=False,previous_training_retained=100,new_training_images=len(added),reused_embeddings=reused,fixed_validation_test=True,old_manifest_sha256=sha(oldroot/'data/manifest.json'),stepmatched_budget=math.ceil(sum(len(x['regions']) for x in old['train'])/8)*40,evaluation_truth='Unreviewed JSON proposal agreement; no expert detection claim')
    dump(ROOT/'results/data_audit.json',audit);print(json.dumps(audit),flush=True)
if __name__=='__main__':main()
