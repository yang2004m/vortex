from pathlib import Path
import argparse,hashlib,json
import numpy as np
from .common import ROOT,read,write,sha,utc,resolve_asset_root

def build_target_cache(assets=None,batch=4):
    import torch
    from PIL import Image
    from safetensors import safe_open
    from transformers import AutoImageProcessor
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from accelerate import init_empty_weights
    assets=resolve_asset_root(assets);out=ROOT/'target_cache';out.mkdir(exist_ok=True);done=out/'receipt.json'
    rows=[r for r in read(assets/'data/manifest.json') if r['domain']=='target'];official=read(assets/'assets/official_encoder.json')
    key=dict(manifest=sha(assets/'data/manifest.json'),vision=sha(assets/'assets/vision.safetensors'),processor=sha(assets/'assets/preprocessor_config.json'),precision='float16',batch=batch)
    if done.exists():
        r=read(done);assert r['inputs']==key and sha(out/'features.npy')==r['features_sha256'];return r
    assert not (out/'features.npy').exists(),'Unsealed target cache exists; do not silently replay.'
    dev=torch.device('cuda:0');cfg=read(assets/'assets/config.json')
    assert sha(assets/'assets/config.json')==official['config_sha256'] and key['processor']==official['preprocessor_sha256']
    vc=Qwen3VLVisionConfig(**cfg['vision_config']);vc._attn_implementation='sdpa'
    with init_empty_weights(include_buffers=False):model=Qwen3VLVisionModel(vc)
    state={};h=hashlib.sha256()
    with safe_open(str(assets/'assets/vision.safetensors'),framework='pt',device='cpu') as f:
        for name in sorted(f.keys()):
            short=name[len('model.visual.'):];t=f.get_tensor(name);state[short]=t
            h.update(short.encode());h.update(str(tuple(t.shape)).encode());h.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    assert h.hexdigest()==official['loaded_vision_tensor_sha256'] and len(state)==315
    model.load_state_dict(state,strict=True,assign=True);del state;model.to(dev,dtype=torch.float16).eval().requires_grad_(False)
    proc=AutoImageProcessor.from_pretrained(str(assets/'assets'),local_files_only=True,trust_remote_code=False,use_fast=True)
    ar=np.lib.format.open_memmap(out/'features.npy',mode='w+',dtype=np.float16,shape=(len(rows),2560,14,14));started=completed=0
    try:
        for start in range(0,len(rows),batch):
            rr=rows[start:start+batch];ims=[]
            for r in rr:
                p=assets/r['image'];assert sha(p)==r['image_sha256']
                with Image.open(p) as im:ims.append(im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC))
            x=proc(images=ims,do_resize=False,return_tensors='pt');assert x['image_grid_thw'].tolist()==[[1,28,28]]*len(rr)
            started+=len(rr)
            with torch.inference_mode():
                v=model(x['pixel_values'].to(dev,dtype=torch.float16),x['image_grid_thw'].to(dev));tokens=v[0] if isinstance(v,tuple) else v.pooler_output
                assert tokens.shape==(len(rr)*196,2560);f=tokens.reshape(len(rr),14,14,2560).permute(0,3,1,2).float().cpu().numpy()
            assert np.isfinite(f).all();ar[start:start+len(rr)]=f.astype(np.float16);completed+=len(rr)
            print(f'Target frozen encoder {completed}/{len(rows)}',flush=True)
        ar.flush();del ar;assert started==completed
        r=dict(status='PASS',utc=utc(),inputs=key,encoder_images_started=started,encoder_images_completed=completed,optimizer_updates=0,
               features_sha256=sha(out/'features.npy'),official_tensor_digest=h.hexdigest(),precision_note='FP16 original B11 frozen encoder/cache convention; task-head training uses BF16.')
        write(done,r);return r
    except BaseException:
        import traceback
        write(out/'failure.json',dict(utc=utc(),started=started,completed=completed,traceback=traceback.format_exc(),automatic_retry=False));raise
    finally:
        del model;torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--assets-root');a=p.parse_args();print(json.dumps(build_target_cache(a.assets_root),ensure_ascii=False,indent=2))
