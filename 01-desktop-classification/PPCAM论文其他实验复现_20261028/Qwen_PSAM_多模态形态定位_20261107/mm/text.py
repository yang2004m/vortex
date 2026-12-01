"""Qwen3-Embedding cache: frozen weights, official last-valid-token pooling."""
from pathlib import Path
import argparse,collections,json,os
import numpy as np
from .common import ROOT,read,write,sha,canonical,utc

def last_token_pool(hidden,mask):
    import torch
    # Handles left and right padding as well as non-contiguous masks; reject empty input.
    assert mask.ndim==2 and (mask.sum(1)>0).all()
    positions=torch.arange(mask.shape[1],device=mask.device).expand_as(mask).masked_fill(~mask.bool(),-1).max(1).values
    return hidden[torch.arange(len(hidden),device=hidden.device),positions]

def records(prompts,bank):
    out=[]
    for i,p in enumerate(prompts['prototypes']):
        texts=p['templates' if bank=='morphology' else 'category_templates']
        assert texts
        for text in texts:out.append((i,f'Instruct: {prompts["instruction"]}\nQuery: {text}'))
    return out

def prepare_text(model_path=None,revision=None,device='cuda',dtype='bf16',allow_download=True):
    import torch,torch.nn.functional as F
    from transformers import AutoModel,AutoTokenizer
    prompts=read(ROOT/'prompts.json');cache=ROOT/'text_cache';done=cache/'receipt.json'
    if done.exists():
        r=read(done);assert r['prompts_sha256']==sha(ROOT/'prompts.json') and r['fixture_only'] is False
        if model_path:assert r['requested_model']==str(model_path),'Cached text model differs; use separate package revision.'
        if revision:assert r['requested_revision']==revision
        for bank in ['category','morphology']:assert sha(cache/f'{bank}.npy')==r['cache_sha256'][bank]
        return r
    cache.mkdir(exist_ok=True)
    assert not any(cache.glob('*.npy')),'Incomplete cache exists; preserve and inspect rather than replay.'
    requested=str(model_path or prompts['model_id']);path=Path(requested)
    if path.is_dir():snapshot=path.resolve();commit=None
    else:
        if not allow_download:raise FileNotFoundError('Text model not local; supply --text-model or permit explicit download.')
        from huggingface_hub import snapshot_download
        snapshot=Path(snapshot_download(requested,revision=revision or 'main',allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','merges.txt']))
        commit=snapshot.name
    cfg=read(snapshot/'config.json');assert cfg.get('model_type')=='qwen3' and cfg['hidden_size']==1024,'Expected Qwen3-Embedding-0.6B (1024 dimensions).'
    model_files={str(p.relative_to(snapshot)):sha(p) for p in sorted(snapshot.rglob('*')) if p.is_file() and p.suffix in ['.json','.safetensors','.txt','.model','.jinja']}
    assert any(k.endswith('.safetensors') for k in model_files)
    dev=torch.device(device);dt=torch.bfloat16 if dtype=='bf16' and dev.type=='cuda' else torch.float32
    if dev.type=='cuda':assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tokenizer=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,padding_side='left')
    model=AutoModel.from_pretrained(str(snapshot),local_files_only=True,trust_remote_code=False,torch_dtype=dt,attn_implementation='sdpa',use_safetensors=True).to(dev)
    model.eval().requires_grad_(False);assert not any(p.requires_grad for p in model.parameters())
    started=completed=0;hashes={};details={}
    try:
        for bank in ['morphology','category']:
            rr=records(prompts,bank);vectors=[]
            for start in range(0,len(rr),8):
                texts=[t for _,t in rr[start:start+8]]
                # No truncation is permitted: verify the planned short prompts before model execution.
                batch=tokenizer(texts,padding=True,truncation=False,return_tensors='pt')
                assert batch['input_ids'].shape[1]<=256,'Prompt exceeds frozen length budget.'
                batch={k:v.to(dev) for k,v in batch.items()};started+=len(texts)
                with torch.inference_mode():
                    out=model(**batch,use_cache=False);v=F.normalize(last_token_pool(out.last_hidden_state,batch['attention_mask']).float(),dim=1)
                assert torch.isfinite(v).all();completed+=len(texts);vectors.extend(v.cpu().numpy())
            prototypes=[]
            for k in range(len(prompts['prototypes'])):
                arr=np.stack([v for (i,_),v in zip(rr,vectors) if i==k]).mean(0);arr/=max(float(np.linalg.norm(arr)),1e-12);prototypes.append(arr)
            ar=np.stack(prototypes).astype(np.float32);np.save(cache/f'{bank}.npy',ar,allow_pickle=False);hashes[bank]=sha(cache/f'{bank}.npy')
            details[bank]=dict(shape=list(ar.shape),templates=[t for _,t in rr],cosine_matrix=(ar@ar.T).tolist())
        r=dict(status='PASS',utc=utc(),fixture_only=False,requested_model=requested,requested_revision=revision,resolved_snapshot=str(snapshot),resolved_commit=commit,
            model_files_sha256=model_files,prompts_sha256=sha(ROOT/'prompts.json'),pooling='last valid token, normalize each template, mean within prototype, renormalize',
            precision=str(dt),token_limit=256,text_sequences_started=started,text_sequences_completed=completed,optimizer_updates=0,
            model_frozen=True,cache_sha256=hashes,banks=details,torch=torch.__version__,transformers=__import__('transformers').__version__)
        assert started==completed;write(done,r);return r
    except BaseException:
        import traceback
        write(cache/'failure.json',dict(status='FAILED',traceback=traceback.format_exc(),text_sequences_started=started,text_sequences_completed=completed,automatic_retry=False));raise
    finally:
        del model
        if dev.type=='cuda':torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--model');p.add_argument('--revision');p.add_argument('--device',default='cuda');p.add_argument('--offline',action='store_true');a=p.parse_args()
    print(json.dumps(prepare_text(a.model,a.revision,a.device,allow_download=not a.offline),ensure_ascii=False,indent=2))
