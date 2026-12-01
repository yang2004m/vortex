import torch
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionAttention,apply_rotary_pos_emb_vision
def enable():
    def forward(self,hidden_states,cu_seqlens,rotary_pos_emb=None,position_embeddings=None,**kwargs):
        assert not self.training
        length=hidden_states.shape[0]
        q,k,v=self.qkv(hidden_states).reshape(length,3,self.num_heads,-1).permute(1,0,2,3).unbind(0)
        q,k=apply_rotary_pos_emb_vision(q,k,*position_embeddings)
        maximum=int((cu_seqlens[1:]-cu_seqlens[:-1]).max().item())
        out=torch.ops.aten._flash_attention_forward(q.contiguous(),k.contiguous(),v.contiguous(),cu_seqlens,cu_seqlens,maximum,maximum,0.,False,False,scale=self.scaling)[0]
        return self.proj(out.reshape(length,-1).contiguous())
    Qwen3VLVisionAttention.forward=forward
