"""CPU-only check of every crop, label guard, parent split, and existing mask."""
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from common import ROOT,OLD,read,write,sha,utc
from crops import intersection

def main():
    current=read(ROOT/'data/current.json');out=Path(current['path']);manifest=read(out/'manifest.json')
    assert sha(out/'manifest.json')==current['manifest_sha256'];rs=manifest['rows']
    src=read(OLD/'data/reuse_01/synthetic.json')['rows'];lookup={r['id']:r for r in src};masks={};counts=Counter()
    for r in rs:
        original=lookup[r['source_id']];assert sha(r['image'])==r['image_sha256']
        with Image.open(r['image']) as im:assert im.size==(440,440)
        assert r['split']==original['split'] and r['parent_group_id']==original['parent_group_id']
        w=r['window_xyxy'];x1,y1,x2,y2=w;assert x2-x1==y2-y1 and 0<=x1<x2<=440 and 0<=y1<y2<=440
        if r['label']:
            assert len(original['boxes'])==1
            assert all(x1<=b[0]-12 and y1<=b[1]-12 and x2>=b[2]+12 and y2>=b[3]+12 for b in original['boxes'])
        else:
            assert all(intersection(w,[b[0]-16,b[1]-16,b[2]+16,b[3]+16])==0 for b in original['boxes'])
            if original['mask']:
                p=original['mask']
                if p not in masks:masks[p]=np.asarray(Image.open(p).convert('L'))
                assert not masks[p][y1:y2,x1:x2].any(),'Negative crop contains designated positive mask '+r['id']
        counts[(r['split'],r['label'])]+=1
    sets={s:{r['parent_group_id'] for r in rs if r['split']==s} for s in ['train','validation','test']}
    assert not (sets['train']&sets['validation'] or sets['train']&sets['test'] or sets['validation']&sets['test'])
    receipt={'status':'PASS','utc':utc(),'images':len(rs),'counts':{str(k):v for k,v in counts.items()},
        'all_sizes':[440,440],'all_negative_crops_empty_in_designated_positive_masks':True,
        'parent_split_disjoint':True,'new_independent_shapes':0,'gpu_forwards':0,'updates':0,'manifest_sha256':sha(out/'manifest.json')}
    write(ROOT/'checks/crop_dataset.json',receipt);print(receipt,flush=True)

if __name__=='__main__':main()
