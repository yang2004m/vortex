"""Candidate B-only adapter policy. No training or model load at import time.

This is a proposed adaptation of existing Qwen3-VL merger paths. It is not a
reproduction of the paper's large-scale pretraining or a measured improvement.
"""
import re

TARGET_REGEX = r'model\.(?:language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)|visual\.(?:merger|deepstack_merger_list\.[0-2])\.linear_fc[12])'
LANGUAGE_TENSORS = 144
MERGER_TENSORS = 16
TOTAL_ELEMENTS = 3424256


def lora_config():
    from peft import LoraConfig
    return LoraConfig(r=8,lora_alpha=16,lora_dropout=0.0,bias='none',
                      task_type='CAUSAL_LM',target_modules=TARGET_REGEX)


def verify_trainable_policy(model):
    trainable={n:p for n,p in model.named_parameters() if p.requires_grad}
    language={n:p for n,p in trainable.items() if '.language_model.' in n}
    merger={n:p for n,p in trainable.items() if '.visual.' in n}
    assert len(trainable)==160 and len(language)==LANGUAGE_TENSORS and len(merger)==MERGER_TENSORS
    assert set(trainable)==set(language)|set(merger)
    assert all('.lora_A.' in n or '.lora_B.' in n for n in trainable)
    for name in language:
        assert re.search(r'\.language_model\.layers\.\d+\.self_attn\.(q_proj|v_proj)\.lora_[AB]\.default\.weight$',name)
    for name in merger:
        assert re.search(r'\.visual\.(?:merger|deepstack_merger_list\.[0-2])\.linear_fc[12]\.lora_[AB]\.default\.weight$',name)
    assert sum(p.numel() for p in language.values())==2949120
    assert sum(p.numel() for p in merger.values())==475136
    assert sum(p.numel() for p in trainable.values())==TOTAL_ELEMENTS
    return {'language_tensors':len(language),'merger_tensors':len(merger),
        'trainable_elements':TOTAL_ELEMENTS,'trainable_names':list(trainable),
        'backbone_parameters_trainable':False}
