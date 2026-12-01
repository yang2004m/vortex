from pathlib import Path
import hashlib,json,os,random,time,datetime
import numpy as np
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)
def append(p,o):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a',encoding='utf-8') as f:f.write(json.dumps({'utc':utc(),**o},ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def canonical(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def seed(s):
    import torch
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def state_digest(model):
    h=hashlib.sha256()
    for k,t in model.state_dict().items():
        a=t.detach().cpu().contiguous();h.update(k.encode());h.update(str(tuple(a.shape)).encode());h.update(a.reshape(-1).view(__import__('torch').uint8).numpy().tobytes())
    return h.hexdigest()
def torch_save(p,o):
    import torch
    p=Path(p);tmp=p.with_suffix('.tmp');torch.save(o,tmp);os.replace(tmp,p)
