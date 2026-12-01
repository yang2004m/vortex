"""Stateless, target-preserving augmentation. Image/box convention: pixel edges.

Only scale and translation: axis-aligned boxes transform exactly. No rotation,
crop label dropping, pseudo real masks, or inference-time extra passes.
"""
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from study import detector,base,digest

SIZE=448


def transformed_boxes(boxes,scale,tx,ty):
    b=np.asarray(boxes,np.float64).reshape(-1,4)
    return ((b-224.)*scale+224.+np.asarray([tx,ty,tx,ty])).tolist()


def acceptable(boxes):
    b=np.asarray(boxes,float).reshape(-1,4)
    if not np.isfinite(b).all() or (b<0).any() or (b>448).any() or not (b[:,2:]>b[:,:2]).all():return False
    try:detector.detection_targets([b.tolist()],448)
    except detector.TargetCollisionError:return False
    return True


def parameters(seed,step,record_id,boxes):
    token=hashlib.sha256(f'aug448_v1/{seed}/{step}/{record_id}'.encode('ascii')).digest()
    rng=np.random.default_rng(int.from_bytes(token[:8],'little'))
    enabled=bool(rng.random()<.8)
    p=dict(enabled=enabled,scale=1.,tx=0.,ty=0.,attempts=0,affine_fallback=False,
           gamma=1.,gain=1.,bias=0.,blur_sigma=0.,noise_sigma=0.,noise_seed=int.from_bytes(token[8:16],'little'))
    if not enabled:return p
    for attempt in range(1,17):
        scale=float(rng.uniform(.9,1.1));tx=float(rng.uniform(-.04,.04)*448);ty=float(rng.uniform(-.04,.04)*448)
        if acceptable(transformed_boxes(boxes,scale,tx,ty)):
            p.update(scale=scale,tx=tx,ty=ty,attempts=attempt);break
    else:p.update(attempts=16,affine_fallback=True)
    p.update(gamma=float(rng.uniform(.8,1.25)),gain=float(rng.uniform(.8,1.2)),bias=float(rng.uniform(-.02,.02)),
             blur_sigma=float(rng.uniform(.35,.9)) if rng.random()<.25 else 0.,noise_sigma=float(rng.uniform(0,.015)))
    return p


def warp(image,scale,tx,ty):
    assert image.shape==(3,448,448) and image.device.type=='cpu'
    if scale==1. and tx==ty==0.:return image.clone()
    # Pixel-edge output center x+.5 maps to source: (x+.5-224-tx)/s+224.
    x=torch.arange(448,dtype=torch.float32)+.5;y=x.clone()
    yy,xx=torch.meshgrid(y,x,indexing='ij')
    gx=2*((xx-224.-tx)/scale+224.)/448.-1.
    gy=2*((yy-224.-ty)/scale+224.)/448.-1.
    grid=torch.stack((gx,gy),-1).unsqueeze(0)
    return F.grid_sample(image.unsqueeze(0),grid,mode='bilinear',padding_mode='zeros',align_corners=False)[0]


def apply(image,boxes,p):
    if not p['enabled']:return image.clone(),[list(x) for x in boxes]
    b=transformed_boxes(boxes,p['scale'],p['tx'],p['ty'])
    assert len(b)==len(boxes) and acceptable(b)
    out=warp(image,p['scale'],p['tx'],p['ty'])
    out=(out.clamp(0,1).pow(p['gamma'])*p['gain']+p['bias']).clamp(0,1)
    sigma=p['blur_sigma']
    if sigma:
        coords=torch.arange(-2,3,dtype=torch.float32)
        kernel=torch.exp(-coords.square()/(2*sigma*sigma));kernel/=kernel.sum()
        kernel2=(kernel[:,None]*kernel[None,:]).view(1,1,5,5).repeat(3,1,1,1)
        out=F.conv2d(F.pad(out.unsqueeze(0),(2,2,2,2),mode='reflect'),kernel2,groups=3)[0]
    if p['noise_sigma']:
        rng=np.random.default_rng(p['noise_seed'])
        noise=torch.from_numpy(rng.normal(0,p['noise_sigma'],(1,448,448)).astype(np.float32))
        out=(out+noise).clamp(0,1)  # shared monochrome noise, not RGB color artifacts
    assert out.shape==image.shape and torch.isfinite(out).all() and out.min()>=0 and out.max()<=1
    return out,b


def batch(records,plan):
    assert [x['id'] for x in records]==plan['sample_ids']
    images=[];boxes=[]
    for record,pp in zip(records,plan['augmentation_parameters']):
        bb=base.scale_boxes(record['boxes'],record['width'],record['height'],448)
        assert parameters(plan['seed'],plan['step'],record['id'],bb)==pp
        im,b=apply(base.record_image(record,448),bb,pp);images.append(im);boxes.append(b)
    detector.detection_targets(boxes,448)
    n=len(images)
    return dict(image=torch.stack(images),boxes=boxes,curve=torch.zeros(n,1,112,112),
                tangent=torch.zeros(n,2,112,112),tangent_valid=torch.zeros(n,1,112,112))
