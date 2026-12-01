"""Seal already generated images after a gallery receipt variable error, no regeneration."""
from pathlib import Path
import shutil,json,collections
from PIL import Image
import numpy as np
from common import ROOT,read,write,sha,utc
def main():
    run=Path(read(ROOT/'latest_run.json')['run']);m=read(run/'dataset/manifest.json')
    assert m['rendered_images']==len(m['rows'])==2304 and len(m['groups'])==384
    assert len({r['id'] for r in m['rows']})==2304
    assert not (run/'mobilenet').exists() and not (run/'qwen').exists()
    checked=0
    for r in m['rows']:
        p=run/'dataset'/r['image'];assert sha(p)==r['image_sha256']
        with Image.open(p) as im:assert im.size==(440,440) and im.mode=='L';im.verify()
        assert len(r['boxes'])==int(r['present'])
        for b in r['boxes']:
            x1,y1,x2,y2=b;assert 0<=x1<x2<=440 and 0<=y1<y2<=440
            corners=np.array([[x1,y1],[x1,y2],[x2,y1],[x2,y2]])
            assert np.max(np.linalg.norm(corners-219.5,axis=1))<213
        checked+=1
    assert len(list((run/'dataset/images').glob('*.png')))==2304
    assert len(list((run/'contact_sheets').glob('page_*.jpg')))==24
    text=(run/'全部新合成图.html').read_text(encoding='utf-8')
    assert '__ROWS__' not in text and all(r['id'] in text for r in m['rows'])
    parents={s:{r['parent_group_id'] for r in m['rows'] if r['split']==s} for s in ['train','validation','test']}
    assert all(not parents[a]&parents[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
    repair=run/'review/gallery_receipt_repair';repair.mkdir(parents=True,exist_ok=False)
    shutil.copy2(run/'failure.json',repair/'original_failure.json')
    shutil.copy2(run/'source/gallery.py',repair/'original_gallery.py')
    shutil.copy2(ROOT/'gallery.py',repair/'repaired_gallery.py')
    shutil.copy2(__file__,repair/Path(__file__).name)
    write(run/'gallery_receipt.json',{'images_listed':2304,'images_on_disk':2304,'pages':24,'per_page':96,
        'html_sha256':sha(run/'全部新合成图.html'),'selection':'all images, manifest order, no best-of selection'})
    write(run/'postprocess_repair_receipt.json',{'utc':utc(),'original_error':'gallery receipt NameError: per should be perpage',
        'repair_scope':'CPU verification and receipt writing only; images, geometry, labels, existing HTML and sheets unchanged',
        'regenerated_images':0,'new_model_forwards':0,'new_optimization':0,'history_directory':str(repair),
        'checked_png_size_mode_hash':checked,'all_parent_sources_disjoint':True})
    write(run/'dataset_ready_receipt.json',{'utc':utc(),'images':2304,'geometry_groups':384,
        'present_images':sum(r['present'] for r in m['rows']),'negative_images':sum(not r['present'] for r in m['rows']),
        'split_counts':dict(collections.Counter(r['split'] for r in m['rows'])),
        'all_image_integrity_checks':'PASS','manifest_sha256':sha(run/'dataset/manifest.json'),
        'semantic_annotation_review':'pending user inspection; negative replacement may retain ambiguous dim contours',
        'training_started':False,'new_model_forward':0,'new_optimizer_updates':0})
    write(ROOT/'latest_run.json',{'run':str(run),'phase':'all 2304 images and complete gallery ready; no new training started'})
    print(json.dumps(read(run/'dataset_ready_receipt.json'),ensure_ascii=False))
if __name__=='__main__':main()
