import json,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
R=Path(__file__).resolve().parent;torch.set_num_threads(8);sys.path.insert(0,'/root/autodl-tmp/qwen/models/Qwen3-VL-Embedding-2B')
from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
model=Qwen3VLEmbedder(model_name_or_path='/root/autodl-tmp/qwen/models/Qwen3-VL-Embedding-2B',torch_dtype=torch.bfloat16,attn_implementation='sdpa')
rows=json.loads((R/'manifest.json').read_text(encoding='utf-8'))['images'];items=[]
for r in rows[:4]:
    with Image.open(R/r['asset']) as im:im=im.convert('RGB')
    items.append({'image':im})
    for size in [64,110,176]:
        for dx in [0,100,200,264]:items.append({'image':im.crop((dx,100,dx+size,100+size))})
with torch.inference_mode():
    torch.cuda.synchronize();t=time.time();a=model.process(items).float();a=torch.nn.functional.normalize(a,dim=1);torch.cuda.synchronize();baseline=time.time()-t
    from vision_varlen import enable
    enable();t=time.time();b=model.process(items).float();b=torch.nn.functional.normalize(b,dim=1);torch.cuda.synchronize();fast=time.time()-t
result={'n_inputs':len(items),'reference_seconds':baseline,'packed_seconds':fast,'min_cosine':float((a*b).sum(1).min()),'max_abs_error':float((a-b).abs().max()),'torch':torch.__version__,'source':'PyTorch 2.7.1 aten::_flash_attention_forward; same rotary embeddings and projections; image boundaries set by cu_seqlens'}
assert result['min_cosine']>.99999 and result['max_abs_error']<.001,result
(R/'varlen_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
