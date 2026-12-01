import json,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from vision_varlen import enable
R=Path(__file__).resolve().parent;torch.set_num_threads(8);sys.path.insert(0,'/root/autodl-tmp/qwen/models/Qwen3-VL-Embedding-2B')
from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
model=Qwen3VLEmbedder(model_name_or_path='/root/autodl-tmp/qwen/models/Qwen3-VL-Embedding-2B',torch_dtype=torch.bfloat16,attn_implementation='sdpa');enable();rows=json.loads((R/'manifest.json').read_text(encoding='utf-8'))['images'];items=[]
for r in rows[:4]:
    with Image.open(R/r['asset']) as im:im=im.convert('RGB')
    items.append({'image':im})
    for size in [64,110,176]:
        for dx in [0,100,200,264]:items.append({'image':im.crop((dx,100,dx+size,100+size))})
with torch.inference_mode():
    torch.cuda.synchronize();t=time.time();a=torch.nn.functional.normalize(model.process(items).float(),dim=1);torch.cuda.synchronize();baseline=time.time()-t
    groups={}
    for i,item in enumerate(items):groups.setdefault(item['image'].size,[]).append(i)
    b=torch.empty_like(a);torch.cuda.synchronize();t=time.time()
    for ids in groups.values():b[ids]=torch.nn.functional.normalize(model.process([items[i] for i in ids]).float(),dim=1)
    torch.cuda.synchronize();fast=time.time()-t
result={'inputs':len(items),'mixed_seconds':baseline,'grouped_seconds':fast,'min_cosine':float((a*b).sum(1).min()),'max_abs_error':float((a-b).abs().max()),'changes':['group images by native dimensions, restore original row order; original cache behavior retained']}
assert result['min_cosine']>.99999 and result['max_abs_error']<.001,result
(R/'bucket_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
