"""Pinned read-only reference components and local-only experiment utilities."""
from pathlib import Path
import hashlib
import json
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
BRIDGE=ROOT.parent/'形态到极光定位桥梁_20261018'
REPLAY=ROOT.parent/'几何回放迁移对照_20261019'
sys.path.insert(0,str(ROOT/'snapshots'))
import reference_replay as ref
import numpy as np
import torch

engine=ref.engine
SEEDS=(26,42,2026)
SOURCE_SHA='79e8d0e3460b8ca77fce9103a743bceb391b6456a19c8e4dde4eaae3f8115b6a'
PARENT_BINDING_SHA='11d234a07cd50ec238531ea3616605b11868fc1489cbbba8e6db9f83ff5b06cf'
SCOPE=('Exploratory historical date-group OOF:39 positive images/45 provided boxes, '
       '28 date groups and 3 shared-source fine-tuning seeds. Historical cases have '
       'been repeatedly viewed. Not new expert labels, independent physical events, '
       'external blind validation, or real-negative deployment validation.')

sha=ref.sha256
read=ref.read
atomic_json=ref.atomic_json
utc_now=ref.utc_now
model_state_hash=ref.model_state_hash
seed_all=ref.seed_all
rng_state=ref.rng_state
restore_rng=ref.restore_rng


def entry(path):
    p=Path(path).absolute()
    return dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size)


def verify_entry(item):
    p=Path(item['path'])
    if not p.is_file() or p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:
        raise RuntimeError('Bound input/transaction changed: '+str(p))


def commit(path,payload):
    p=Path(path)
    if p.exists():
        prior=read(p)
        assert prior['payload']==payload and prior['payload_sha256']==engine.digest_object(payload),str(p)
    else:
        atomic_json(p,dict(created_utc=utc_now(),payload=payload,payload_sha256=engine.digest_object(payload)))
    return sha(p)


def records():
    rr=read(ROOT/'data/legacy39.json')['records']
    assert len(rr)==39 and sum(len(x['boxes']) for x in rr)==45
    assert len({x['group_id'] for x in rr})==28
    for group in {x['group_id'] for x in rr}:
        assert len({x['fold'] for x in rr if x['group_id']==group})==1
    for fold,n in enumerate((13,12,14)):
        test=[x for x in rr if x['fold']==fold];train=[x for x in rr if x['fold']!=fold]
        assert len(test)==n and sum(len(x['boxes']) for x in test)==15
        assert not {x['group_id'] for x in test}&{x['group_id'] for x in train}
    return rr


def base_protocol():return read(BRIDGE/'protocol.json')
def source_arm():return next(x for x in base_protocol()['arms'] if x['name']=='geometry_pretrained')


def new_model(device):
    from resolution import ResolutionDetector
    arm=source_arm()
    assert sha(arm['checkpoint'])==SOURCE_SHA
    model=ResolutionDetector(Path(base_protocol()['source_assets']),pretrained=True)
    checkpoint=torch.load(arm['checkpoint'],map_location='cpu',weights_only=False)
    model.load_state_dict(checkpoint['model'],strict=True)
    model.encoder.requires_grad_(False).eval()
    return model.to(device)


def cache_index():
    out={(x['seed'],x['step']):x for x in read(ROOT/'data/cache_manifest.json')['records']}
    assert len(out)==1800
    return out


def cache_batch(seed,step,index=None):
    item=(index or cache_index())[(seed,step)]
    verify_entry(item)
    with np.load(item['path'],allow_pickle=False) as z:
        out={k:torch.from_numpy(z[k].copy()) for k in ('image','curve','tangent','tangent_valid')}
        meta=json.loads(str(z['metadata'].item()))
    assert meta['seed']==seed and meta['step']==step
    assert out['image'].shape==(2,3,224,224)
    assert all(torch.isfinite(v).all() for v in out.values())
    return out


def record_image(record,size):
    if size==224:return engine.record_image(record)
    from PIL import Image
    assert size==448
    assert sha(record['path'])==record['sha256']
    with Image.open(record['path']) as im:
        assert im.size==(record['width'],record['height'])
        arr=np.asarray(im.convert('RGB').resize((size,size),Image.Resampling.BILINEAR),np.float32)/255.
    return torch.from_numpy(np.moveaxis(arr,-1,0).copy())


def scale_boxes(boxes,width,height,size=448,inverse=False):
    if size==224:return engine.scale_boxes(boxes,width,height,inverse=inverse)
    assert size==448 and width>0 and height>0
    b=np.asarray(boxes,np.float64).reshape(-1,4)
    if not np.isfinite(b).all():raise ValueError('Nonfinite boxes')
    factors=np.asarray([width,height,width,height],np.float64)/size
    b=b*factors if inverse else b/factors
    return np.clip(b,0.,[width,height,width,height] if inverse else np.full(4,size)).tolist()


def original_predictions(predictions,width,height,size=448):
    b=scale_boxes([[p[k] for k in ('x1','y1','x2','y2')] for p in predictions],width,height,size,inverse=True)
    return [dict(zip(('x1','y1','x2','y2'),box),score=float(p['score'])) for box,p in zip(b,predictions)]


def make_batch(rr,size=448):
    if size==224:return engine.make_batch(rr)
    from resolution import detection_targets
    b=[scale_boxes(r['boxes'],r['width'],r['height'],size) for r in rr]
    detection_targets(b,size)
    n=len(rr);g=size//4
    return dict(image=torch.stack([record_image(r,size) for r in rr]),boxes=b,
                curve=torch.zeros(n,1,g,g),tangent=torch.zeros(n,2,g,g),tangent_valid=torch.zeros(n,1,g,g))
