from pathlib import Path
import datetime,hashlib,json,os,random,tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def canonical(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def write(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def append(path,event):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a',encoding='utf-8') as f:f.write(json.dumps({'utc':utc(),**event},ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
def seed(value):
    import torch
    random.seed(value);np.random.seed(value);torch.manual_seed(value)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(value)
def state_sha(model):
    import torch
    h=hashlib.sha256()
    for name,t in model.state_dict().items():
        t=t.detach().cpu().contiguous();h.update(name.encode());h.update(str(tuple(t.shape)).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def save_torch(path,obj):
    import torch
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def resolve_asset_root(path=None):
    if path:return Path(path).resolve()
    if (ROOT/'data/manifest.json').is_file():return ROOT
    local=ROOT/'local_paths.json'
    if local.is_file():return Path(read(local)['b11_assets']).resolve()
    raise FileNotFoundError('Missing data/manifest.json. Upload the full server bundle, or specify --assets-root.')
