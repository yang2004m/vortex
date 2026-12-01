import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import BitsAndBytesConfig

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
HVRG = ROOT/'AuroraAlign-HVRG'/'data'
PREV = ROOT/'qwen_activation_patch_20261118'
ID = 'original100_target_T0038'
LAYER = 3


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
    items = json.loads((ROOT/'qwen_region_observe_20261118'/'results.json').read_text(encoding='utf-8'))['regions']
    src = next(r for r in items if r['id']=='V5')
    annotation = next(r for r in read_csv(ROOT/'aurora_qwen_embedding_study'/'data'/'annotations'/'annotated_images.csv') if r['image_id']==ID)
    assert src['image_id'] == annotation['image_id']
    frame = Image.open(src['source']).convert('RGB')
    x1,y1,x2,y2 = src['crop_xyxy']
    with Image.open(PREV/'V5_clean.png') as original:
        assert np.array_equal(np.asarray(frame.crop((x1,y1,x2,y2))),np.asarray(original))
    original = frame.copy()
    with Image.open(PREV/'V5_blurred.png') as blurred:
        original.paste(blurred,(x1,y1))
    gt = json.loads(annotation['box_xyxy'])
    proposals = []
    for row in read_csv(HVRG/'proposal_lists'/'proposals_selected.csv'):
        if row['image_id']==ID:
            box = [int(float(row[k])) for k in ('xmin','ymin','xmax','ymax')]
            proposals.append(dict(id=row['patch_id'], box=box, iou=iou(gt,box), d8_rank=int(row['rank']),
                                  d8_score=float(row['d8_score'])))
    assert len(proposals)==10
    return frame,original,src['crop_xyxy'],gt,sorted(proposals,key=lambda r:r['d8_rank'])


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
    dist = (((ux-.45)/.30)**2 + ((uy-.62)/.31)**2).flatten()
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
