"""Fixed448 visual computation; same tensors and losses, frozen prefix memoization."""
import types,contextlib,collections
import torch
from torch.nn import functional as F
from fast_common import original
from online import Online

def batch_attention(self,hidden_states,cu_seqlens,rotary_pos_emb=None,position_embeddings=None,**kwargs):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
    seq=hidden_states.shape[0];n=784;assert seq%n==0;batch=seq//n;assert cu_seqlens.numel()==batch+1
    q,k,v=self.qkv(hidden_states).reshape(seq,3,self.num_heads,-1).permute(1,0,2,3).unbind(0)
    cos,sin=position_embeddings;q,k=apply_rotary_pos_emb_vision(q,k,cos,sin)
    def grouped(t):return t.reshape(batch,n,self.num_heads,-1).transpose(1,2)
    a=F.scaled_dot_product_attention(grouped(q),grouped(k),grouped(v),dropout_p=0.,is_causal=False,scale=self.scaling)
    return self.proj(a.transpose(1,2).reshape(seq,-1).contiguous())

class FastOnline(Online):
    def __init__(self,c,counts=None):
        super().__init__(c,counts);assert c['id'] in ('U0','U3','U6')
        self.prefix=24 if c['id']=='U0' else 20 if c['id']=='U3' else 0
        self.complete_cache=c['id']=='U0';self.cache={};self.geometry_cache={};self.cache_device=c.get('cache_device','cuda')
        for block in self.vision.blocks:block.attn.forward=types.MethodType(batch_attention,block.attn)
        if not c['gradient_checkpointing']:self.vision.gradient_checkpointing_disable()
    def packed(self,ids):
        values=[]
        for ix in ids:
            ix=int(ix)
            if ix not in self.pixels:
                p=self.enc.processor(images=self.images([ix]),do_resize=False,return_tensors='pt')
                assert p['image_grid_thw'].tolist()==[[1,28,28]]
                self.pixels[ix]=p['pixel_values'].contiguous()
            self.pixels.move_to_end(ix);values.append(self.pixels[ix])
        return torch.cat(values).to(self.device),torch.tensor([[1,28,28]]*len(ids),device=self.device)
    def geometry(self,batch):
        if batch not in self.geometry_cache:
            grid=torch.tensor([[1,28,28]]*batch,device=self.device)
            rot=self.vision.rot_pos_emb(grid).reshape(batch*784,-1);emb=torch.cat((rot,rot),-1)
            cu=torch.arange(batch+1,device=self.device,dtype=torch.int32)*784
            self.geometry_cache[batch]=(cu,(emb.cos(),emb.sin()))
        return self.geometry_cache[batch]
    def run_blocks(self,h,start,end,batch):
        cu,pos=self.geometry(batch)
        for block in self.vision.blocks[start:end]:h=block(h,cu_seqlens=cu,position_embeddings=pos)
        return h
    def prefix_forward(self,ids):
        assert not any(p.requires_grad for p in self.vision.patch_embed.parameters())
        assert not any(p.requires_grad for p in self.vision.pos_embed.parameters())
        assert not any(p.requires_grad for b in self.vision.blocks[:self.prefix] for p in b.parameters())
        self.counts['frozen_prefix_images_started']+=len(ids)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            x,grid=self.packed(ids);h=self.vision.patch_embed(x)+self.vision.fast_pos_embed_interpolate(grid)
            h=self.run_blocks(h,0,self.prefix,len(ids))
            if self.complete_cache:
                assert not any(p.requires_grad for p in self.vision.merger.parameters());h=self.vision.merger(h)
        self.counts['frozen_prefix_images_completed']+=len(ids)
        length=196 if self.complete_cache else 784;stored=h.detach().to(self.cache_device)
        for j,ix in enumerate(ids):self.cache[(int(ix),len(ids))]=stored[j*length:(j+1)*length].contiguous()
    def encode_chunk(self,ids,training):
        n=len(ids)
        if self.prefix:
            keys=[(i,n) for i in ids];missing=any(k not in self.cache for k in keys)
            self.counts['frozen_prefix_cache_hits']+=sum(k in self.cache for k in keys)
            # Preserve original visual GEMM/conv batch shapes. Even a single missing row
            # is recomputed with its partner; singleton evaluation has a separate key.
            if missing:self.prefix_forward(ids)
            h=torch.cat([self.cache[k] for k in keys]).to(self.device)
            if self.complete_cache:
                self.counts['encoder_images_started']+=n if missing else 0;self.counts['encoder_images_completed']+=n if missing else 0
                return h.reshape(n,14,14,2560).permute(0,3,1,2).float()
        self.counts['encoder_images_started']+=n;self.counts['trainable_tail_images_started']+=n
        ctx=contextlib.nullcontext() if training and self.train_vision else torch.no_grad()
        with ctx,torch.autocast('cuda',dtype=torch.bfloat16):
            if not self.prefix:
                x,grid=self.packed(ids);h=self.vision.patch_embed(x)+self.vision.fast_pos_embed_interpolate(grid)
            h=self.run_blocks(h,self.prefix,24,n);h=self.vision.merger(h)
        self.counts['encoder_images_completed']+=n;self.counts['trainable_tail_images_completed']+=n
        return h.reshape(n,14,14,2560).permute(0,3,1,2).float()
    def encode(self,ids,training=True):
        ids=list(map(int,ids));self.counts['feature_requests']+=len(ids)
        self.vision.train(training and self.train_vision)
        for block in self.vision.blocks[:self.prefix]:block.eval();block.gradient_checkpointing=False
        # Group task-head work while preserving visual arithmetic shapes of size2.
        # Retain the small visual graphs until the combined loss backward uses them.
        return torch.cat([self.encode_chunk(ids[s:s+2],training) for s in range(0,len(ids),2)],0)
