"""Load only signed official visual tensors; no language model or remote code."""
import json,hashlib,torch
from torch import nn
from common import ROOT,read,sha
class Encoder(nn.Module):
    def __init__(self,device):
        super().__init__()
        from safetensors import safe_open
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
        from transformers import AutoImageProcessor
        from accelerate import init_empty_weights
        a=ROOT/'assets';expected=read(a/'official_encoder.json');c=read(a/'config.json')
        assert c['model_type']=='qwen3_vl' and sha(a/'config.json')==expected['config_sha256']
        assert sha(a/'preprocessor_config.json')==expected['preprocessor_sha256']
        config=Qwen3VLVisionConfig(**c['vision_config']);config._attn_implementation='sdpa'
        with init_empty_weights(include_buffers=False):self.vision=Qwen3VLVisionModel(config)
        state={};h=hashlib.sha256()
        with safe_open(str(a/'vision.safetensors'),framework='pt',device='cpu') as f:
            for key in f.keys():
                short=key[len('model.visual.'):];tensor=f.get_tensor(key);state[short]=tensor
                h.update(short.encode());h.update(str(tuple(tensor.shape)).encode());h.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        assert h.hexdigest()==expected['loaded_vision_tensor_sha256'] and len(state)==315
        self.vision.load_state_dict(state,strict=True,assign=True);del state
        self.vision.to(device=device,dtype=torch.float16).eval().requires_grad_(False)
        self.processor=AutoImageProcessor.from_pretrained(str(a),local_files_only=True,trust_remote_code=False,use_fast=True)
        self.device=device;self.receipt=expected
    @torch.inference_mode()
    def encode(self,images):
        from PIL import Image
        images=[im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC) for im in images]
        x=self.processor(images=images,do_resize=False,return_tensors='pt');grid=x['image_grid_thw']
        assert grid.tolist()==[[1,28,28]]*len(images)
        out=self.vision(x['pixel_values'].to(self.device,dtype=torch.float16),grid.to(self.device))
        tokens=out[0] if isinstance(out,tuple) else out.pooler_output
        assert tokens.shape==(len(images)*196,2560)
        return tokens.reshape(len(images),14,14,2560).permute(0,3,1,2).float()
