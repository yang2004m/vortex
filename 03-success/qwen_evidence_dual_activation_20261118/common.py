import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from PIL import Image
from transformers import BitsAndBytesConfig

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
HVRG = ROOT/'AuroraAlign-HVRG'/'data'
PREV = ROOT/'qwen_activation_patch_20261118'
ID = 'original100_target_T0038'
LAYER = 3


def enlarge(image):
    factor = 224 / max(image.size)
    return image.resize(tuple(round(v*factor) for v in image.size), Image.Resampling.BICUBIC)


def quant():
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                              bnb_4bit_compute_dtype=torch.float16,
                              bnb_4bit_use_double_quant=True)


def save(name, value):
    (OUT/name).write_text(json.dumps(value, ensure_ascii=False, indent=2),encoding='utf-8')


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def data():
    items = json.loads((OUT/'selection.json').read_text(encoding='utf-8'))
    item = next(x for x in items if Path(x['image']).name=='N20031228G020650.jpg' and x['region_id']=='R1')
    frame = Image.open(item['image']).convert('RGB')
    box = item['box']
    pixels = np.asarray(frame.crop(box),dtype=np.float32)
    h,w = pixels.shape[:2]
    y,x = np.mgrid[:h,:w]
    r = (((x+.5)/w-.48)/.31)**2 + (((y+.5)/h-.50)/.32)**2
    alpha = np.clip((1.3-r)/.6,0,1)
    alpha = (alpha**2*(3-2*alpha))[...,None]
    blur = gaussian_filter(pixels,(5,5,0))
    offset = (alpha*(pixels-blur)).sum((0,1))/alpha.sum()
    edited_crop = Image.fromarray(np.clip(np.rint(pixels + alpha*(blur+offset-pixels)),0,255).astype('uint8'))
    edited = frame.copy()
    edited.paste(edited_crop,tuple(box[:2]))
    cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
    boxes = []
    for dx,dy,scale in [(0,-8,1.05),(-12,0,1),(12,0,1),(0,12,1),(-18,12,1.6),
                        (16,-13,1.4),(0,0,1.5),(-75,0,1),(75,0,1),(0,65,1)]:
        x1,y1 = max(0,min(frame.width-round(w*scale),round(cx+dx-w*scale/2))),max(0,min(frame.height-round(h*scale),round(cy+dy-h*scale/2)))
        boxes.append([x1,y1,x1+round(w*scale),y1+round(h*scale)])
    assert len(set(map(tuple,boxes)))==len(boxes)
    proposals = [dict(id=f'P{i:02d}',box=b,iou=iou(box,b),proposal_index=i) for i,b in enumerate(boxes,1)]
    save('case.json',item)
    frame.crop(box).save(OUT/'reference_crop.png')
    edited_crop.save(OUT/'edited_crop.png')
    return frame,edited,box,box,proposals


def iou(a,b):
    inter = max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)


def groups(batch, patch_box, v5_box, model):
    (t,h,w), = batch['image_grid_thw'].tolist()
    assert t==1
    merge = model.config.vision_config.spatial_merge_size
    h,w = h//merge,w//merge
    ids = (batch['input_ids'][0]==model.config.image_token_id).nonzero().flatten()
    assert len(ids)==h*w
    y,x = np.mgrid[:h,:w]
    x = patch_box[0]+(x+.5)*(patch_box[2]-patch_box[0])/w
    y = patch_box[1]+(y+.5)*(patch_box[3]-patch_box[1])/h
    ux = (x-v5_box[0])/(v5_box[2]-v5_box[0])
    uy = (y-v5_box[1])/(v5_box[3]-v5_box[1])
    dist = (((ux-.48)/.31)**2 + ((uy-.50)/.32)**2).flatten()
    focal = np.flatnonzero(dist<=1.0)
    peripheral = np.flatnonzero(dist>=1.3)
    n = min(len(focal),len(peripheral))
    a = focal[np.argsort(dist[focal])[:n]]
    b = peripheral[np.argsort(-dist[peripheral])[:n]]
    return {'target':ids[a], 'outer':ids[b]}


def capture(layer, batch, forward, positions):
    states = {}
    def hook(module,args):
        if args[0].shape[1] == batch['input_ids'].shape[1]:
            for key, ix in positions.items():
                states[key] = args[0][:,ix].clone()
    handle = layer.register_forward_pre_hook(hook)
    try:
        value = forward(batch)
    finally:
        handle.remove()
    assert len(states)==len(positions)
    return value, states


def patched(layer,batch,forward,positions,states):
    called = False
    def hook(module,args):
        nonlocal called
        if args[0].shape[1] != batch['input_ids'].shape[1]:
            return
        hidden = args[0].clone()
        hidden[:,positions] = states
        called = True
        return (hidden,*args[1:])
    handle = layer.register_forward_pre_hook(hook)
    try:
        value = forward(batch)
    finally:
        handle.remove()
    assert called
    return value


