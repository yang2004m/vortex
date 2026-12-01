"""Frozen official encoders and a common trainable single-instance localization head."""
from pathlib import Path
import json
import math
import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from common import ROOT, sha, write

class MobileEncoder(nn.Module):
    def __init__(self,device,assets):
        super().__init__()
        import torchvision
        from torchvision.models import mobilenet_v3_small, MobileNet_V3_Small_Weights
        torch.hub.set_dir(str(Path(assets)/'torchhub'))
        weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1
        model=mobilenet_v3_small(weights=weights)
        self.features=model.features.to(device).eval().requires_grad_(False)
        self.device=device
        self.channels=576
        self.mean=torch.tensor([.485,.456,.406],device=device)[None,:,None,None]
        self.std=torch.tensor([.229,.224,.225],device=device)[None,:,None,None]
        self.receipt={'name':'MobileNetV3-Small ImageNet1K_V1 frozen features',
            'torchvision_version':torchvision.__version__,'weights_url':weights.url,
            'parameter_count':sum(p.numel() for p in self.features.parameters()),
            'weights_sha256':{p.name:sha(p) for p in (Path(assets)/'torchhub/checkpoints').glob('*.pth')}}
    @torch.no_grad()
    def encode(self,images,size):
        a=np.stack([np.asarray(im.convert('RGB').resize((size,size),Image.Resampling.BICUBIC),dtype=np.float32)/255 for im in images])
        x=torch.from_numpy(a).permute(0,3,1,2).to(self.device)
        return self.features((x-self.mean)/self.std).float()

class QwenEncoder(nn.Module):
    def __init__(self,model_path,device):
        super().__init__()
        from safetensors import safe_open
        import transformers
        model_path=Path(model_path)
        config=json.loads((model_path/'config.json').read_text(encoding='utf-8'))
        if config['model_type']=='qwen3_vl':
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel as Vision
            from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig as Config
        elif config['model_type']=='qwen3_5':
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel as Vision
            from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig as Config
        else:
            raise ValueError('Unsupported Qwen vision architecture; never substitute random weights')
        from transformers import AutoImageProcessor
        from accelerate import init_empty_weights
        vc=Config(**config['vision_config'])
        vc._attn_implementation='sdpa'
        with init_empty_weights(include_buffers=False):
            vision=Vision(vc)
        index_path=model_path/'model.safetensors.index.json'
        if index_path.exists():
            mapping=json.loads(index_path.read_text(encoding='utf-8'))['weight_map']
            selected={k:v for k,v in mapping.items() if k.startswith('model.visual.')}
            if not selected:
                raise RuntimeError('No model.visual weights in official index')
            shards=sorted(set(selected.values()))
        else:
            shards=['model.safetensors']
            selected=None
        state={}
        vision_parameters=0
        digest=hashlib.sha256()
        for shard in shards:
            with safe_open(str(model_path/shard),framework='pt',device='cpu') as f:
                for key in f.keys():
                    if key.startswith('model.visual.'):
                        short=key[len('model.visual.'):]
                        tensor=f.get_tensor(key)
                        state[short]=tensor
                        vision_parameters+=tensor.numel()
                        digest.update(short.encode('utf-8'))
                        digest.update(str(tuple(tensor.shape)).encode('ascii'))
                        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
        vision.load_state_dict(state,strict=True,assign=True)
        del state
        dtype=torch.float16 if device.type=='cuda' else torch.float32
        self.vision=vision.to(device=device,dtype=dtype).eval().requires_grad_(False)
        self.processor=AutoImageProcessor.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
        self.channels=vc.out_hidden_size
        self.device=device
        self.dtype=dtype
        self.receipt={'name':f"{config['model_type']} frozen official visual encoder + custom head",
            'model_path':str(model_path),'transformers_version':transformers.__version__,
            'config_sha256':sha(model_path/'config.json'),'vision_parameter_count':vision_parameters,
            'depth':vc.depth,'hidden_size':vc.hidden_size,'merged_feature_channels':vc.out_hidden_size,
            'loaded_vision_tensor_sha256':digest.hexdigest(),
            'vision_keys_loaded':len(self.vision.state_dict()),'weight_source_shards':shards,
            'language_model_loaded':False,'quantized':False,'dtype':str(dtype),
            'preprocessor_sha256':sha(model_path/'preprocessor_config.json'),
            'index_sha256':sha(index_path) if index_path.exists() else None}
    @torch.no_grad()
    def encode(self,images,size):
        images=[im.convert('RGB').resize((size,size),Image.Resampling.BICUBIC) for im in images]
        inputs=self.processor(images=images,do_resize=False,return_tensors='pt')
        grid=inputs['image_grid_thw']
        assert grid.tolist()==[[1,size//16,size//16]]*len(images)
        output=self.vision(inputs['pixel_values'].to(device=self.device,dtype=self.dtype),grid.to(self.device))
        if isinstance(output,tuple):
            tokens=output[0]
        elif hasattr(output,'pooler_output'):
            tokens=output.pooler_output
        else:
            raise RuntimeError('Unverified Qwen vision output API')
        g=size//32
        assert tokens.shape==(len(images)*g*g,self.channels),tuple(tokens.shape)
        return tokens.reshape(len(images),g,g,self.channels).permute(0,3,1,2).float()

class LocalizationHead(nn.Module):
    def __init__(self,channels,seed=27):
        super().__init__()
        # Adapter parameter counts differ because encoder channels differ. The common head is identical.
        torch.manual_seed(seed-1)
        self.adapter=nn.Sequential(nn.Conv2d(channels,64,1),nn.GroupNorm(8,64),nn.GELU())
        torch.manual_seed(seed)
        self.shared=nn.Sequential(nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU(),
            nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.GELU())
        self.objectness=nn.Conv2d(64,1,1)
        self.box=nn.Conv2d(64,4,1)
        nn.init.constant_(self.objectness.bias,-2.2)
    def forward(self,features):
        x=F.normalize(features.float(),p=2,dim=1)*math.sqrt(features.shape[1])
        x=self.shared(self.adapter(x))
        return self.objectness(x),self.box(x)

def dense_boxes(raw):
    n,_,h,w=raw.shape
    yy,xx=torch.meshgrid(torch.arange(h,device=raw.device),torch.arange(w,device=raw.device),indexing='ij')
    cx=(xx+.5+.5*torch.tanh(raw[:,0]))/w
    cy=(yy+.5+.5*torch.tanh(raw[:,1]))/h
    wh=raw[:,2:].sigmoid()
    return torch.stack([cx-wh[:,0]/2,cy-wh[:,1]/2,cx+wh[:,0]/2,cy+wh[:,1]/2],dim=-1).clamp(0,1)

def generalized_iou(p,g):
    lo=torch.maximum(p[:,:2],g[:,:2])
    hi=torch.minimum(p[:,2:],g[:,2:])
    inter=(hi-lo).clamp_min(0).prod(-1)
    area_p=(p[:,2:]-p[:,:2]).clamp_min(0).prod(-1)
    area_g=(g[:,2:]-g[:,:2]).clamp_min(0).prod(-1)
    union=area_p+area_g-inter
    iou=inter/union.clamp_min(1e-7)
    enclosing=(torch.maximum(p[:,2:],g[:,2:])-torch.minimum(p[:,:2],g[:,:2])).prod(-1)
    return iou-(enclosing-union)/enclosing.clamp_min(1e-7)

def loss_function(logits,raw,rows):
    n,_,h,w=logits.shape
    heat=torch.zeros_like(logits)
    positives=[]
    target_boxes=[]
    yy,xx=torch.meshgrid(torch.arange(h,device=logits.device),torch.arange(w,device=logits.device),indexing='ij')
    for i,row in enumerate(rows):
        if row['boxes']:
            gt=torch.tensor(row['boxes'][0],device=logits.device,dtype=torch.float32)/440
            cx,cy=(gt[:2]+gt[2:])/2
            ix=min(w-1,int(cx.item()*w)); iy=min(h-1,int(cy.item()*h))
            heat[i,0]=torch.exp(-((xx-ix)**2+(yy-iy)**2)/2)
            positives.append((i,iy,ix))
            target_boxes.append(gt)
    prob=logits.sigmoid().clamp(1e-5,1-1e-5)
    pos=heat.eq(1)
    obj=(-(1-prob).pow(2)*prob.log()*pos-prob.pow(2)*(1-prob).log()*(1-heat).pow(4)*(~pos)).sum()/max(1,len(positives))
    boxes=dense_boxes(raw)
    box_loss=raw.sum()*0
    if positives:
        pred=torch.stack([boxes[i,y,x] for i,y,x in positives])
        gt=torch.stack(target_boxes)
        box_loss=5*F.smooth_l1_loss(pred,gt)+(1-generalized_iou(pred,gt)).mean()
    return obj+box_loss,{'objectness':float(obj.detach()),'box':float(box_loss.detach())}

@torch.no_grad()
def decode(logits,raw):
    score,index=logits.sigmoid().flatten(1).max(1)
    boxes=dense_boxes(raw).reshape(len(raw),-1,4)
    result=[]
    for i in range(len(raw)):
        box=(boxes[i,index[i]]*440).cpu().tolist()
        result.append({'score':float(score[i]),'xyxy':[float(v) for v in box]})
    return result
