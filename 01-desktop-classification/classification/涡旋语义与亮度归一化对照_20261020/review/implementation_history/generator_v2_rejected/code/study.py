"""Immutable, bounded four-cell semantic/photometric comparison."""
import os,sys,json,hashlib,shutil
from pathlib import Path
sys.dont_write_bytecode=True
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).absolute().parent.parent
PARENT=ROOT.parent/'高分辨率真实定位对照_20261019'
PARENT_SHA='ac0a8c51314bda4cad62fa3c6678ab54fba3ad603e370cc8b8fdfdbc7cd4ae7e'
sys.path.insert(0,str(PARENT/'code'))
import common as base
import resolution as detector
import numpy as np
import torch
sha=base.sha;read=base.read;entry=base.entry;verify=base.verify_entry
atomic_json=base.atomic_json;commit=base.commit;utc_now=base.utc_now
digest=base.engine.digest_object
CONTROL='B00_raw_replay448_reused'
ARMS=('B10_lcn448','B01_semantic448','B11_lcn_semantic448')
CANDIDATE=ARMS[2]
SCOPE=('Exploratory historical date-group OOF:39 positive images/45 provided boxes/28 dates; '
       'repeatedly developed cases, common pretrained source. Screen uses one fine-tuning seed26. '
       'Not independent events, new expert annotation, blind external validation, or negative-image deployment validation.')
def cfg():return read(ROOT/'protocol.json')
def records():
    rr=read(ROOT/'data/legacy39.json')['records'];assert rr==base.records();return rr
def is_lcn(arm):return arm in (ARMS[0],ARMS[2])
def is_semantic(arm):return arm in (ARMS[1],ARMS[2])
def tensor_hash(t):return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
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
    with temp.open('xb') as f:np.savez_compressed(f,**arrays);f.flush();os.fsync(f.fileno())
    os.replace(temp,p);return entry(p)
def csvfile(path,rows):
    import csv
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def status(state,**kwargs):
    value=dict(state=state,updated_utc=utc_now(),**kwargs)
    atomic_json(ROOT/'results/pipeline_status.json',value);print(json.dumps(value,ensure_ascii=False),flush=True)
def require_space():
    free=shutil.disk_usage(ROOT).free
    if free<1.5*1024**3:raise RuntimeError('Free storage below1.5GiB floor; do not delete old results')
    total=sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
    if total>1.5*1024**3:raise RuntimeError('New experiment1.5GiB disk budget exceeded')
    return free
def frozen_paths():
    pp=[ROOT/'protocol.json',ROOT/'实验说明.md',ROOT/'review/后续检查说明.md',ROOT/'review/preflight.json']
    for name in ('code','data'):pp += [p for p in (ROOT/name).rglob('*') if p.is_file()]
    return sorted(set(pp),key=str)
def verify_binding(dependencies=True):
    p=read(ROOT/'results/binding.json');assert digest(p['payload'])==p['payload_sha256'];p=p['payload']
    assert p['root']==str(ROOT) and p['frozen_set']==[str(x.relative_to(ROOT)) for x in frozen_paths()]
    for x in p['files']:verify(x)
    if dependencies:
        for x in p['dependencies']:verify(x)
    assert p['environment']['python']==sys.executable and p['environment']['torch']==torch.__version__
    assert p['environment']['cuda']==torch.version.cuda
    return sha(ROOT/'results/binding.json')
def delta_state(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items() if not k.startswith('encoder.')}
def strict_reconstruct(model,saved):
    assert saved['checkpoint_format']=='exact_nonencoder_delta_v1' and saved['source_sha256']==base.SOURCE_SHA
    full=model.state_dict();assert set(saved['model'])=={k for k in full if not k.startswith('encoder.')}
    assert base.model_state_hash(model.encoder)==saved['encoder_sha256']
    full.update(saved['model']);model.load_state_dict(full,strict=True)
    assert base.model_state_hash(model)==saved['model_state_sha256']
    assert base.model_state_hash(model.encoder)==saved['encoder_sha256']
    return model
