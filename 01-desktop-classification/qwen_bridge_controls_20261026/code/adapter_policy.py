"""Explicit adapter targets; no allocation or training at import."""
import re
LANG=r'model\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)'
MERGER=r'model\.visual\.(?:merger|deepstack_merger_list\.[0-2])\.linear_fc[12]'

def config(arm):
    from peft import LoraConfig
    if arm in ['P1_merger','reference144']:
        return LoraConfig(r=8,lora_alpha=16,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',
            target_modules=LANG if arm=='reference144' else '(?:'+LANG+'|'+MERGER+')')
    assert arm=='Pcap_language'
    ranks={f'model.language_model.layers.{i}.self_attn.q_proj':10 for i in range(20,36)}
    return LoraConfig(r=9,lora_alpha=18,lora_dropout=0.,bias='none',task_type='CAUSAL_LM',
        target_modules=LANG,rank_pattern=ranks,alpha_pattern={k:20 for k in ranks})

def expected(arm):return (144,2949120) if arm=='reference144' else ((160,3424256) if arm=='P1_merger' else (144,3424256))

def verify(model,arm):
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    count,elements=expected(arm)
    assert len(params)==count and sum(p.numel() for p in params.values())==elements
    assert all('.lora_A.default.weight' in n or '.lora_B.default.weight' in n for n in params)
    for n,m in model.named_modules():
        if isinstance(getattr(m,'scaling',None),dict) and 'default' in m.scaling:assert m.scaling['default']==2,(n,m.scaling)
    for n,p in params.items():
        r=p.shape[0] if '.lora_A.' in n else p.shape[1]
        if '.visual.' in n:assert arm=='P1_merger' and r==8
        else:
            layer=int(re.search(r'\.layers\.(\d+)\.',n).group(1))
            expected_r=(10 if '.q_proj.' in n and layer>=20 else 9) if arm=='Pcap_language' else 8
            assert r==expected_r,(n,r,expected_r)
    return {'adapter_tensors':count,'trainable_elements':elements,'trainable_names':list(params)}

def initialize(model,source,arm,seed):
    import torch,math
    params={n:p for n,p in model.named_parameters() if p.requires_grad}
    assert len(source)==144
    assert all(torch.count_nonzero(t)==0 for n,t in source.items() if '.lora_B.' in n)
    # Extra capacity has its own RNG. Caller restores the signed common training RNG.
    devices=[] if all(p.device.type=='cpu' for p in params.values()) else [0]
    with torch.random.fork_rng(devices=devices),torch.no_grad():
        torch.manual_seed(seed)
        for n,p in params.items():
            if '.lora_A.' in n:torch.nn.init.kaiming_uniform_(p,a=math.sqrt(5))
            else:p.zero_()
            if n in source:
                t=source[n].to(p.device)
                if '.lora_A.' in n:p[:8].copy_(t)
                else:p[:,:8].copy_(t)
            else:assert arm=='P1_merger' and '.visual.' in n
    for n,t in source.items():
        p=params[n].detach().cpu()
        assert torch.equal(p[:8] if '.lora_A.' in n else p[:,:8],t)
    return verify(model,arm)

def gradient_groups(model,arm):
    import torch
    result={}
    if arm!='P1_merger':return result
    for name in ['merger']+[f'deepstack_merger_list.{i}' for i in range(3)]:
        grads=[p.grad for n,p in model.named_parameters() if f'.visual.{name}.' in n and p.requires_grad and p.grad is not None]
        result[name]={'present':len(grads),'finite':all(bool(torch.isfinite(g).all()) for g in grads),
                      'nonzero':sum(bool(torch.count_nonzero(g)) for g in grads)}
    return result
