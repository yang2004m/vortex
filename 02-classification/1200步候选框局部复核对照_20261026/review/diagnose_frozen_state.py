from pathlib import Path
import sys,json,hashlib,traceback
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from runtime import *
from PIL import Image,ImageDraw
OUT=ROOT/'review/recovery_attempt_1'

def numeric(model):
    allowed=set(read(ROOT/'data/runtime_bias_contract.json')['allowed_exact_dtype_transition_keys'])
    h=hashlib.sha256()
    for n,v in sorted(model.state_dict().items()):
        if '.lora_' in n:continue
        h.update(n.encode())
        if n in allowed:
            assert v.dtype in [torch.float16,torch.float32]
            x=v.detach().cpu();half=x.half();assert torch.equal(x.float(),half.float()),n
            h.update(tensor_sha(half).encode())
        else:h.update(tensor_sha(v).encode())
    return h.hexdigest()

def snapshot(model):
    return {n:{'sha256':tensor_sha(v),'dtype':str(v.dtype),'shape':list(v.shape)} for n,v in model.state_dict().items() if '.lora_' not in n}

def main():
    assert not (OUT/'diagnostic.json').exists()
    assert read(ROOT/'review/worker_exit.json')['exit_code']==1
    verify_binding(full=True)
    model,proc=load_model();w=warm(model,proc);before=snapshot(model);canon=numeric(model)
    expected=read(Path(P['source_root'])/'review/preflight.json')['frozen_numeric_sha256']
    assert canon==expected
    allowed=set(read(ROOT/'data/runtime_bias_contract.json')['allowed_exact_dtype_transition_keys'])
    values={n:v.detach().cpu().clone() for n,v in model.state_dict().items() if n in allowed}
    im=Image.new('RGB',(448,448),(15,15,15));ImageDraw.Draw(im).rectangle([110,100,320,340],outline=(0,220,255),width=1)
    inp,meta=prepare_images(proc,[im,im]);inp={k:v.cuda() for k,v in inp.items()}
    with model.disable_adapter(),torch.inference_mode():
        out=model(**inp,use_cache=True,logits_to_keep=1,return_dict=True)
    assert torch.isfinite(out.logits).all();del out
    model.requires_grad_(False)
    after_forward=snapshot(model)
    with model.disable_adapter(),torch.inference_mode():
        g=model.generate(**inp,max_new_tokens=2,do_sample=False,num_beams=1,use_cache=True)
    model.requires_grad_(False)
    after_generation=snapshot(model)
    changed=[n for n in before if before[n]!=after_generation[n]]
    for n in changed:
        v=model.state_dict()[n]
        assert n in allowed and n in values and set([before[n]['dtype'],after_generation[n]['dtype']])<=set(['torch.float16','torch.float32']),n
        assert torch.equal(values[n].float(),v.detach().cpu().float()),n
    assert numeric(model)==canon==expected
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    result={'state':'PASS_ALLOWED_EXACT_BIAS_DTYPE_CHANGE_REPRODUCED','time':utc(),
        'scope':'Synthetic-only runtime diagnostic; original failed terminal lacks a per-key snapshot, so this fixture does not retroactively prove its whole final state.',
        'explicit_synthetic_forwards':3,'synthetic_generation_calls':1,'synthetic_generated_tokens':int(g.shape[1]-inp['input_ids'].shape[1]),
        'real_image_calls':0,'optimizer_updates':0,'changed_keys':changed,
        'changed_after_forward':[n for n in before if before[n]!=after_forward[n]],
        'all_changed_bias_values_exact':True,'nonallowed_keys_unchanged':True,
        'numeric_digest_matches_source_1200_runtime':True,'numeric_sha256':canon,
        'before':before,'after_forward':after_forward,'after_generation':after_generation}
    put(OUT/'diagnostic.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['before','after_forward','after_generation']}),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException:
        put(OUT/'diagnostic_failure.json',{'time':utc(),'traceback':traceback.format_exc()});raise
