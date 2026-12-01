import collections,concurrent.futures
from pathlib import Path
from PIL import Image
from common import ROOT,read,write,sha,verify,utc

def main():
    if (ROOT/'checks/preparation.json').exists():
        verify(read(ROOT/'data/input_binding.json'));verify(read(ROOT/'checks/validated_source.json'))
        print('Frozen inputs verified; no training or repeated fixture.',flush=True);return
    prior=ROOT.parent/'三方法全新训练_20261103';completed=Path(read(prior/'latest_completed.json')['path'])
    receipt=read(completed/'completion_receipt.json');assert receipt['status']=='PASS'
    assert read(completed/'supervisor_exit.json')['exit_code']==0
    real=[{k:r[k] for k in ['id','image','image_sha256','label','split']} for r in read(prior/'data/real.json')]
    targets=read(prior/'data/targets.json');inputs={str(prior/'data/real.json'):sha(prior/'data/real.json'),str(completed/'completion_receipt.json'):sha(completed/'completion_receipt.json')}
    for r in real+targets:
        inputs[r['image']]=r['image_sha256']
        with Image.open(r['image']) as im:im.verify()
    roles=collections.defaultdict(set)
    for r in real:roles[r['image_sha256']].add(r['split'])
    assert all(len(v)==1 for v in roles.values())
    folder=ROOT.parent.parent/'1';ext={'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}
    assert {str(p) for p in folder.rglob('*') if p.is_file() and p.suffix.lower() in ext}=={r['image'] for r in targets}
    reference=read(prior/'data/official_encoder.json');model=Path(read(ROOT/'config.json')['qwen_official_model'])
    for name,key in [('config.json','config_sha256'),('preprocessor_config.json','preprocessor_sha256'),('model.safetensors.index.json','index_sha256')]:
        assert sha(model/name)==reference[key];inputs[str(model/name)]=reference[key]
    for name in reference['weight_source_shards']:inputs[str(model/name)]=sha(model/name)
    original=ROOT.parent.parent/'code_stable'
    for p in [original/'train.py',*(original/'models').glob('*.py')]:
        assert sha(p)==sha(ROOT/'vendor/stable'/p.relative_to(original));inputs[str(p)]=sha(p)
    baseline=completed/'A_PPCAM_real'
    for p in [baseline/'predictions.json',baseline/'training_receipt.json',baseline/'history.json',
              *[baseline/'panels'/(r['id']+suffix+'.jpg') for r in targets for suffix in ['_box','_heat']]]:
        assert sha(p)==receipt['outputs_sha256'][str(p.relative_to(completed))];inputs[str(p)]=sha(p)
    assert {r['id']:r['image_sha256'] for r in read(baseline/'predictions.json')}=={r['id']:r['image_sha256'] for r in targets}
    def check(item):
        p,h=item
        if sha(p)!=h:raise RuntimeError('Changed frozen input '+p)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(check,inputs.items()))
    write(ROOT/'data/real.json',real);write(ROOT/'data/targets.json',targets);write(ROOT/'data/official_encoder.json',reference)
    write(ROOT/'data/baseline.json',{'path':str(baseline)});write(ROOT/'data/input_binding.json',inputs)
    write(ROOT/'checks/preparation.json',{'status':'PASS','utc':utc(),'real_counts':dict(collections.Counter(r['split'] for r in real)),
        'target_files':len(targets),'image_level_only':True,'feature_cache_used':False,'historical_head_weights_loaded':False,
        'GPU_forwards':0,'optimization_updates':0})
    print('DATA PASS; class-only, no feature cache, targets='+str(len(targets)),flush=True)

if __name__=='__main__':main()
