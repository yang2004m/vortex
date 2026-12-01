"""Independent online-vision suite. No old task checkpoint is loaded."""
from pathlib import Path
import os,sys,json,hashlib,datetime,random
ROOT=Path(__file__).resolve().parent
BASE=Path(os.environ.get('AURORA_BASE',ROOT.parent/'B方案_云端完整消融_20261104/aurora_b_cloud')).resolve()
sys.path.insert(0,str(BASE))
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
def append(p,v):
    with Path(p).open('a',encoding='utf-8') as f:f.write(json.dumps({'utc':utc(),**v},ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def digest(items):
    import torch
    h=hashlib.sha256()
    for name,p in sorted(items):
        t=p.detach().cpu().contiguous();h.update(name.encode());h.update(str(tuple(t.shape)).encode());h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def seed(s):
    import numpy as np,torch
    random.seed(s);np.random.seed(s);torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def rows():
    from experiments import BASE as task
    titles=['在线冻结基线','只训练主merger','末2层＋merger','末4层＋merger','末8层＋merger','末4层视觉LoRA r8＋merger','全输出路径视觉解冻','只在合成阶段解冻末4层','只在真实阶段解冻末4层']
    return [dict(id='U'+str(i),title=t,task=dict(task),source_epochs=20,real_epochs=100,
                 warmup_source_epochs=2,vision_lr=1e-6,merger_lr=1e-5,lora_lr=1e-5,
                 precision='bf16',micro_batch=2,gradient_checkpointing=True,lora_rank=8,
                 sampling_seed=126,seed=s,job=f'U{i}_seed{s}',optimizer_updates=7020)
            for s in (26,27,28) for i,t in enumerate(titles)]
def active(c,phase,epoch):
    if c['id']=='U0':return False
    if phase=='source' and epoch<=c['warmup_source_epochs']:return False
    if c['id']=='U7' and phase!='source':return False
    if c['id']=='U8' and phase=='source':return False
    return True
def code_seal():
    seal=read(ROOT/'code_manifest.json')
    for n,h in seal.items():assert sha(ROOT/n)==h,'Changed new suite source: '+n
    return sha(ROOT/'code_manifest.json')
def verify_base():
    seal=read(BASE/'package_code_manifest.json')
    for n,h in seal.items():assert sha(BASE/n)==h,'Changed original source: '+n
    assets=read(BASE/'data/assets_receipt.json')
    for n,r in assets['files'].items():assert sha(BASE/n)==r['sha256'],'Changed original input: '+n
    return dict(code=sha(BASE/'package_code_manifest.json'),assets=sha(BASE/'data/assets_receipt.json'))
