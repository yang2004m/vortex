"""Bounded stage2; old experiments and the failed augmentation arm stay read-only."""
import os,sys,json,hashlib,shutil
from pathlib import Path
sys.dont_write_bytecode=True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).absolute().parent.parent
PARENT=ROOT.parent/'高分辨率真实定位对照_20261019'
STAGE1=ROOT.parent/'真实形态泛化增强_20261019'
PARENT_SHA='ac0a8c51314bda4cad62fa3c6678ab54fba3ad603e370cc8b8fdfdbc7cd4ae7e'
sys.path.insert(0,str(PARENT/'code'))
import common as base
import resolution as detector
import numpy as np
import torch
sha=base.sha;read=base.read;entry=base.entry;verify=base.verify_entry
atomic_json=base.atomic_json;commit=base.commit;utc_now=base.utc_now
digest=base.engine.digest_object
SEEDS=(26,42,2026)
ARM='shape_pair448'
CONTROL='geometry_replay448_reused'
SCOPE=base.SCOPE

def cfg():return read(ROOT/'protocol.json')
def records():
    rr=read(ROOT/'data/legacy39.json')['records'];assert rr==base.records();return rr
def tensor_hash(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def immutable(path,value):
    p=Path(path)
    if p.exists():assert read(p)==value,str(p)
    else:atomic_json(p,value)
def save_npz(path,**arrays):
    import uuid
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        with np.load(p,allow_pickle=False) as z:
            assert set(z.files)==set(arrays)
            for k,v in arrays.items():assert np.array_equal(z[k],np.asarray(v)),str(p)+':'+k
        return entry(p)
    temp=p.with_name(p.name+'.tmp-'+uuid.uuid4().hex)
    with temp.open('xb') as f:
        np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(temp,p);return entry(p)
def status(state,**kwargs):
    v=dict(state=state,updated_utc=utc_now(),formal_new_models=9,formal_new_updates_budget=5400,**kwargs)
    atomic_json(ROOT/'results/pipeline_status.json',v);print(json.dumps(v,ensure_ascii=False),flush=True)
def frozen_paths():
    pp=[ROOT/'protocol.json',ROOT/'实验说明.md',ROOT/'review/后续检查说明.md',ROOT/'review/preflight.json']
    for n in ('code','data'):pp += [p for p in (ROOT/n).rglob('*') if p.is_file()]
    return sorted(set(pp),key=str)
def verify_binding(dependencies=True):
    b=read(ROOT/'results/binding.json');p=b['payload']
    assert digest(p)==b['payload_sha256'] and p['root']==str(ROOT)
    assert p['frozen_set']==[str(x.relative_to(ROOT)) for x in frozen_paths()]
    for x in p['files']:verify(x)
    if dependencies:
        for x in p['dependencies']:verify(x)
    assert p['environment']['python']==sys.executable and p['environment']['torch']==torch.__version__
    assert p['environment']['cuda']==torch.version.cuda
    return sha(ROOT/'results/binding.json')
def require_space(gib=1.5):
    free=shutil.disk_usage(ROOT).free
    if free<gib*1024**3:raise RuntimeError(f'Free storage {free/1024**3:.2f}GiB below frozen {gib}GiB floor; no old deletion permitted')
    total=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    if total>1.25*1024**3:raise RuntimeError('New-stage1.25GiB storage budget exceeded; no old deletion permitted')
    return free
def csvfile(path,rows):
    import csv
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for row in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in row.items()})

def delta_state(model):
    """All non-encoder tensors, not a reduced-precision or approximate checkpoint."""
    return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('encoder.')}

def strict_reconstruct(model,saved):
    assert saved['checkpoint_format']=='exact_nonencoder_delta_v1'
    assert saved['source_sha256']==base.SOURCE_SHA
    full=model.state_dict()
    assert set(saved['model'])=={k for k in full if not k.startswith('encoder.')}
    assert base.model_state_hash(model.encoder)==saved['encoder_sha256']
    full.update(saved['model'])
    model.load_state_dict(full,strict=True)
    assert base.model_state_hash(model)==saved['model_state_sha256']
    assert base.model_state_hash(model.encoder)==saved['encoder_sha256']
    return model
