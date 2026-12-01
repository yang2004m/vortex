"""CPU-only manifests and provenance; no model/checkpoint loading."""
import collections, concurrent.futures, re, shutil
from pathlib import Path
from PIL import Image
from common import ROOT,PROJECT,read,write,sha,utc,binding,verify

PRIOR=PROJECT/'Qwen_PPCAM_无S原生特征对照_20261103'
STABLE=PROJECT.parent/'code_stable'

def main():
    expected_file=ROOT/'checks/preparation.json'
    if expected_file.exists():
        verify(read(ROOT/'data/input_binding.json')); verify(read(expected_file)['source_binding'])
        print('Existing CPU preparation verified; no re-preparation or GPU work.');return
    real=read(PRIOR/'data/real.json')['rows']
    syn=read(PRIOR/'data/source.json')['rows']
    ref=read(PROJECT/'Qwen_PPCAM_合成预训练_20261102/runs/20261102_211843_550978/real_encoder.json')
    synrefpath=PROJECT/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985/qwen/encoder_receipt.json'
    synref=read(synrefpath)
    assert synref['loaded_vision_tensor_sha256']==ref['loaded_vision_tensor_sha256']
    official=Path(read(ROOT/'config.json')['qwen_official_model'])
    signed={str(Path(k)):v for k,v in {**read(PRIOR/'data/input_binding.json'),**read(PRIOR/'data/real_feature_binding.json')}.items()}
    inputs={str(PRIOR/'data/real.json'):sha(PRIOR/'data/real.json'),str(PRIOR/'data/source.json'):sha(PRIOR/'data/source.json'),str(synrefpath):sha(synrefpath)}
    for p in [STABLE/'train.py',*(STABLE/'models').glob('*.py')]:
        snap=ROOT/'vendor/stable'/p.relative_to(STABLE)
        assert sha(p)==sha(snap),'Stable code copy differs'
        inputs[str(p)]=sha(p)
    for name,expected in [('config.json',ref['config_sha256']),('preprocessor_config.json',ref['preprocessor_sha256']),('model.safetensors.index.json',ref['index_sha256'])]:
        assert sha(official/name)==expected;inputs[str(official/name)]=expected
    for name in ref['weight_source_shards']: inputs[str(official/name)]=sha(official/name)
    def clean(r,source=False):
        d={k:r[k] for k in ['id','image','image_sha256','label','split']}
        if source:
            d.update({k:r[k] for k in ['boxes','mask','feature','parent_group_id']})
        else:
            d['feature']=str(PROJECT/'Qwen_PPCAM_合成预训练_20261102/cache/real'/f"{r['id']}_v0.npy")
            d['date']=r['date']
        return d
    syn=[clean(r,True) for r in syn];real=[clean(r) for r in real]
    for r in syn+real:
        inputs[r['image']]=r['image_sha256']
        for key in ['feature','mask']:
            p=r.get(key)
            if p:
                assert str(Path(p)) in signed, 'Unsigned source/cache: '+p
                inputs[p]=signed[str(Path(p))]
    # Fail on same content crossing training/validation roles, retain existing date split.
    for rows in [syn,real]:
        roles=collections.defaultdict(set)
        for r in rows: roles[r['image_sha256']].add(r['split'])
        assert all(len(v)==1 for v in roles.values()),'Content leakage in fixed split'
    dates={s:{r['date'] for r in real if r['split']==s} for s in ['train','validation','test_unboxed']}
    assert not dates['train']&dates['validation'] and not dates['train']&dates['test_unboxed']
    target_root=PROJECT.parent/'1';targets=[];train_sha={r['image_sha256'] for r in real if r['split']=='train'}
    train_ids={r['id'] for r in real if r['split']=='train'}
    for p in sorted(target_root.rglob('*')):
        if not p.is_file() or p.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}:continue
        h=sha(p)
        with Image.open(p) as im: im.load();w,he=im.size
        frame=re.search(r'N\d{8}G\d{6}',p.stem)
        targets.append({'id':f'T{len(targets)+1:04d}','image':str(p),'relative':str(p.relative_to(target_root)),
                        'image_sha256':h,'width':w,'height':he,'exact_training_overlap':h in train_sha,
                        'frame_name_training_overlap':bool(frame and frame.group() in train_ids)})
        inputs[str(p)]=h
    assert targets,'No target images'
    def check(item):
        p,h=item
        if sha(p)!=h:raise RuntimeError('Changed dataset or frozen feature '+p)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(check,inputs.items()))
    write(ROOT/'data/real.json',real);write(ROOT/'data/synthetic.json',syn);write(ROOT/'data/targets.json',targets)
    write(ROOT/'data/input_binding.json',inputs);write(ROOT/'data/official_encoder.json',ref)
    receipt={'status':'PASS','utc':utc(),'counts':{'real':dict(collections.Counter(r['split'] for r in real)),
          'synthetic':dict(collections.Counter(r['split'] for r in syn)),'target_files':len(targets)},
          'target_exact_training_overlap':sum(r['exact_training_overlap'] for r in targets),
          'target_frame_name_training_overlap':sum(r['frame_name_training_overlap'] for r in targets),
          'new_gpu_forwards':0,'new_optimization_updates':0,'old_experiment_weights_loaded':False,
          'cache_policy':'Only immutable official frozen visual features reused; no trained head or experiment checkpoint loaded',
          'source_binding':binding()}
    write(expected_file,receipt);print('CPU DATA PASS '+str(receipt['counts']),flush=True)

if __name__=='__main__':main()
