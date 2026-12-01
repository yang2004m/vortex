"""One-time explicit adaptations of the retained upstream snapshot."""
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=ROOT/'code/runtime.py';s=p.read_text(encoding='utf-8')
def replace(a,b):
    global s
    assert a in s,a[:150]
    s=s.replace(a,b)
replace('import copy, random, sys','import copy, random, sys\nfrom adapter_policy import config as adapter_config, verify as verify_policy, initialize as initialize_adapter, gradient_groups, expected')
replace("assert set(params) == set(state) and len(params) == 144","assert set(params) == set(state) and len(params) == expected(ACTIVE_ARM)[0]")
replace('def load_model():','def load_model(arm):\n    global ACTIVE_ARM\n    assert arm in P[\'arms\'] or arm==\'reference144\'\n    ACTIVE_ARM=arm')
start=s.index('    model = get_peft_model(model, LoraConfig(')
end=s.index('    for n,p in params:',start)
s=s[:start]+'''    model = get_peft_model(model, adapter_config(arm))
    params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
    verify_policy(model,arm)
'''+s[end:]
replace('    model.config.use_cache = False', '''    source=torch.load(ROOT/'review/source_initial.pt',map_location='cpu',weights_only=False)
    assert sha(ROOT/'review/source_initial.pt')==P['source_initial_sha256']
    assert source['protocol_sha256']==P['source_initial_protocol_sha256']
    assert source['step']==0 and not source['optimizer']['state']
    initialize_adapter(model,source['adapter'],arm,P['added_adapter_initialization_seed'])
    model.config.use_cache = False''')
replace("assert len(states) == 144","assert len(states) == expected(ACTIVE_ARM)[0]")
replace("'kind':'Full144 LoRA tensors + optimizer/scaler/RNG; frozen base from signed assets'","'kind':f'Full{expected(ACTIVE_ARM)[0]} LoRA tensors + optimizer/scaler/RNG; frozen base from signed assets'")
replace("    if ACTIVE_ARM=='B_knowledge':assert prompt.count(KNOWLEDGE)==1\n    else:assert KNOWLEDGE not in prompt","    assert prompt.count(KNOWLEDGE)==1")
replace("P['knowledge_sha256'] if ACTIVE_ARM=='B_knowledge' else None","P['knowledge_sha256']")
replace("'knowledge_included_once':ACTIVE_ARM=='B_knowledge'","'knowledge_included_once':True")
# Name normalization makes the frozen-value contract invariant to added PEFT wrappers.
replace('def frozen_value_sha(model):',"def canonical(n):return n.replace('.base_layer.','.')\n\ndef frozen_value_sha(model):")
replace("allowed = set(read(ROOT/'data/runtime_bias_contract.json')['allowed_exact_dtype_transition_keys'])","allowed = {canonical(n) for n in read(ROOT/'data/runtime_bias_contract.json')['allowed_exact_dtype_transition_keys']}")
replace('        h.update(name.encode())\n        if name in allowed:', '        h.update(canonical(name).encode())\n        if canonical(name) in allowed:')
replace('assert n in allowed and n in biases','assert canonical(n) in allowed and n in biases')
replace("        event('amp_attempt_start', **context, amp_attempt=attempts, scale=scale.get_scale())", """        limits()
        existing=[r for r in journal() if r['event']=='amp_attempt_start' and r['phase']=='real'] if context['phase']=='real' else []
        assert len(existing)<P['budget']['actual_update_starts_max']
        event('amp_attempt_start', **context, amp_attempt=attempts, scale=scale.get_scale())""")
replace("        nonzero = sum(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in params)","""        groups=gradient_groups(model,ACTIVE_ARM)
        if context['phase']=='preflight':
            assert all(g['present']>0 and g['finite'] and g['nonzero']>0 for g in groups.values()),groups
        nonzero = sum(p.grad is not None and bool(torch.count_nonzero(p.grad)) for p in params)""")
replace("'input_tokens':sum(e['metadata']['input_tokens'] for e in examples),","'merger_gradients':groups, 'input_tokens':sum(e['metadata']['input_tokens'] for e in examples),")
p.write_text(s,encoding='utf-8')
print('Adapted new runtime only. Upstream snapshot and source experiment unchanged.')
