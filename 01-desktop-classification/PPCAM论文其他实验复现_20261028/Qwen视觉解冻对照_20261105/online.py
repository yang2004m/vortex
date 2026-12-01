import contextlib,collections,math
import numpy as np,torch
from torch import nn
from PIL import Image
from protocol import BASE,read,active,digest

class LoRALinear(nn.Module):
    def __init__(self,base,rank=8):
        super().__init__();self.base=base;self.base.requires_grad_(False);self.scale=2.
        self.lora_A=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=base.weight.dtype))
        self.lora_B=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
    def forward(self,x):return self.base(x)+self.scale*torch.nn.functional.linear(torch.nn.functional.linear(x,self.lora_A),self.lora_B)

def configure(vision,c):
    vision.requires_grad_(False);mode=c['id'];depth=len(vision.blocks);assert depth==24
    if mode=='U5':
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if next(vision.parameters()).is_cuda else []):
            torch.manual_seed(c['seed']+5001)
            for block in vision.blocks[-4:]:
                block.attn.qkv=LoRALinear(block.attn.qkv,c['lora_rank']);block.attn.proj=LoRALinear(block.attn.proj,c['lora_rank'])
    n={'U2':2,'U3':4,'U4':8,'U7':4,'U8':4}.get(mode,0)
    allowed=[]
    for name,p in vision.named_parameters():
        selected=False
        if mode!='U0' and name.startswith('merger.'):selected=True
        if mode=='U6' and not name.startswith('deepstack_merger_list.'):selected=True
        if n and name.startswith('blocks.') and int(name.split('.')[1])>=depth-n:selected=True
        if mode=='U5' and ('.lora_A' in name or '.lora_B' in name):selected=True
        if selected:allowed.append(name)
    return allowed

class Online:
    def __init__(self,c,counts=None):
        from encoder import Encoder
        self.c=c;self.counts=counts if counts is not None else collections.Counter();self.device=torch.device('cuda:0')
        # Original signed loader; initial FP16 official tensors are widened to FP32 master weights.
        self.enc=Encoder(self.device);self.vision=self.enc.vision
        self.allowed=configure(self.vision,c);self.vision.float()
        if c['gradient_checkpointing']:self.vision.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        self.rows=read(BASE/'data/manifest.json');ar=np.load(BASE/'data/targets.npz',allow_pickle=False)
        self.targets={k:torch.from_numpy(ar[k]).to(self.device) for k in ar.files}
        self.image_cache={};self.pixels=collections.OrderedDict();self.train_vision=False
    def ids(self,domain,split):return np.array([r['index'] for r in self.rows if r['domain']==domain and r['split']==split],dtype=np.int64)
    def images(self,ids):
        result=[]
        for ix in ids:
            ix=int(ix)
            if ix not in self.image_cache:
                with Image.open(BASE/self.rows[ix]['image']) as im:self.image_cache[ix]=im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC)
            result.append(self.image_cache[ix])
        return result
    def packed(self,ids):
        values=[]
        for ix in ids:
            ix=int(ix)
            if ix not in self.pixels:
                p=self.enc.processor(images=self.images([ix]),do_resize=False,return_tensors='pt')
                assert p['image_grid_thw'].tolist()==[[1,28,28]]
                self.pixels[ix]=p['pixel_values'].contiguous()
                if len(self.pixels)>2048:self.pixels.popitem(last=False)
            self.pixels.move_to_end(ix);values.append(self.pixels[ix])
        return torch.cat(values).to(self.device),torch.tensor([[1,28,28]]*len(ids),device=self.device)
    def phase(self,phase,epoch):
        enabled=active(self.c,phase,epoch);selected=set(self.allowed)
        for n,p in self.vision.named_parameters():p.requires_grad_(enabled and n in selected)
        self.train_vision=enabled;self.vision.train(enabled)
    def encode(self,ids,training=True):
        ids=list(ids);self.counts['encoder_images_started']+=len(ids)
        x,grid=self.packed(ids)
        ctx=contextlib.nullcontext() if training and self.train_vision else torch.no_grad()
        self.vision.train(training and self.train_vision)
        with ctx,torch.autocast('cuda',dtype=torch.bfloat16):out=self.vision(x,grid)
        tokens=out[0] if isinstance(out,tuple) else out.pooler_output
        assert tokens.shape==(len(ids)*196,2560)
        result=tokens.reshape(len(ids),14,14,2560).permute(0,3,1,2).float()
        self.counts['encoder_images_completed']+=len(ids);return result
    def target(self,ids,kind):
        ix=torch.as_tensor(ids,device=self.device);domains=[self.rows[int(i)]['domain'] for i in ids]
        assert all(x==('synthetic' if kind=='source' else 'real') for x in domains)
        return {k:v[ix] for k,v in self.targets.items() if kind=='source' or k=='labels'}
    def state(self):
        allow=set(self.allowed);return {n:p.detach().cpu().clone() for n,p in self.vision.named_parameters() if n in allow}
    def fingerprint(self,frozen=False):
        allow=set(self.allowed);return digest((n,p) for n,p in self.vision.named_parameters() if (n not in allow)==frozen)
    def groups(self):
        groups={k:[] for k in ('vision','merger','lora')};allow=set(self.allowed)
        for n,p in self.vision.named_parameters():
            if n in allow:groups['lora' if '.lora_' in n else 'merger' if n.startswith('merger.') else 'vision'].append(p)
        return [dict(params=v,initial_lr=self.c[k+'_lr'],lr=self.c[k+'_lr'],name=k) for k,v in groups.items() if v]

def source_micro_loss(o,t,c,effective_positive,effective_size):
    from model import source_loss
    _,p=source_loss(o,t,c)
    # Objectness/regression are positive-count normalized; class/P are image means.
    # Simple micro-size scaling would change the original objective on negative microbatches.
    a=max(1,int(t['positive'].sum()))/max(1,effective_positive);b=len(t['labels'])/effective_size
    loss=a*(c['objectness_weight']*p['objectness']+c['box_weight']*p['box'])+b*(c['source_class_weight']*p['image_class']+c['mask_weight']*p['pattern'])
    return loss,p
