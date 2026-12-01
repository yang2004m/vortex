import collections,concurrent.futures,re
from pathlib import Path
from PIL import Image
from common import ROOT,read,write,sha,verify,binding,utc

def main():
    receipt=ROOT/'checks/preparation.json'
    if receipt.exists():
        verify(read(ROOT/'data/input_binding.json'));verify(read(ROOT/'checks/validated_source.json'))
        print('Frozen CPU preparation verified; no repeat fixture or training.',flush=True);return
    prior=ROOT.parent/'三方法全新训练_20261103';completed=Path(read(prior/'latest_completed.json')['path'])
    assert read(completed/'supervisor_exit.json')['exit_code']==0
    original_receipt=read(completed/'completion_receipt.json');assert original_receipt['status']=='PASS'
    inputs={str(completed/'completion_receipt.json'):sha(completed/'completion_receipt.json')};manifests={}
    for name in ['real','synthetic']:
        p=prior/'data'/(name+'.json');inputs[str(p)]=sha(p)
        # A strict whitelist prevents even loading a box/mask into a formal minibatch.
        rows=[{k:r[k] for k in ['id','image','image_sha256','label','split']} for r in read(p)]
        for r in rows:inputs[r['image']]=r['image_sha256']
        roles=collections.defaultdict(set)
        for r in rows:roles[r['image_sha256']].add(r['split'])
        assert all(len(v)==1 for v in roles.values())
        manifests[name]=rows;write(ROOT/'data'/(name+'.json'),rows)
    targets=read(prior/'data/targets.json');folder=ROOT.parent.parent/'1'
    extensions={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}
    assert {str(p) for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in extensions}=={r['image'] for r in targets},'Target folder changed since previous comparison'
    for r in targets:
        inputs[r['image']]=r['image_sha256']
        with Image.open(r['image']) as im:im.load();assert im.size==(r['width'],r['height'])
    write(ROOT/'data/targets.json',targets)
    stable=ROOT.parent.parent/'code_stable'
    for p in [stable/'train.py',*(stable/'models').glob('*.py')]:
        assert sha(p)==sha(ROOT/'vendor/stable'/p.relative_to(stable));inputs[str(p)]=sha(p)
    # Reuse already completed baseline predictions/panels for display, never model initialization.
    baselines={}
    for arm in ['A_PPCAM_real','C_PPCAM_synthetic_real']:
        base=completed/arm;records=read(base/'predictions.json');assert len(records)==len(targets)
        assert {r['id']:r['image_sha256'] for r in records}=={r['id']:r['image_sha256'] for r in targets}
        paths=[base/'predictions.json',base/'training_receipt.json',base/'inference_receipt.json',base/'history.json',
               *[base/'panels'/(r['id']+suffix+'.jpg') for r in targets for suffix in ['_box','_heat']]]
        for p in paths:
            assert sha(p)==original_receipt['outputs_sha256'][str(p.relative_to(completed))],'Changed original baseline output'
            inputs[str(p)]=sha(p)
        baselines[arm]={'path':str(base),'training':read(base/'training_receipt.json')}
    write(ROOT/'data/baselines.json',baselines)
    def check(item):
        p,h=item
        if sha(p)!=h:raise RuntimeError('Changed frozen input: '+p)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(check,inputs.items()))
    write(ROOT/'data/input_binding.json',inputs)
    write(receipt,{'status':'PASS','utc':utc(),'counts':{k:dict(collections.Counter(r['split'] for r in rows)) for k,rows in manifests.items()},
        'target_files':len(targets),'real_or_synthetic_boxes_loaded_into_training':False,
        'historical_model_weights_loaded':False,'new_gpu_forwards':0,'new_optimization_updates':0,
        'baseline_display_reuse_only':True})
    print('LABEL-ONLY DATA PASS; targets='+str(len(targets)),flush=True)

if __name__=='__main__':main()
