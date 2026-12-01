import os,sys,time,shutil,subprocess,json
from pathlib import Path
import numpy as np
import torch
from common import ROOT,read,write,sha,utc

def environment():
    assert torch.cuda.is_available(),'CUDA unavailable; formal training never silently falls back to CPU'
    dev=torch.device('cuda:0');major,minor=torch.cuda.get_device_capability(dev)
    version=tuple(int(s) for s in torch.__version__.split('+')[0].split('.')[:2]);cuda=tuple(map(int,torch.version.cuda.split('.')[:2]))
    if major>=10:assert version>=(2,7) and cuda>=(12,8),'Blackwell requires torch>=2.7 with CUDA>=12.8; use setup_env.sh blackwell'
    assert sys.version_info>=(3,10)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    # Actual kernels, not merely is_available(): incompatible CUDA wheels fail here.
    with torch.no_grad():
        x=torch.randn(32,32,device=dev);y=x@x;torch.cuda.synchronize();assert torch.isfinite(y).all()
    return dict(utc=utc(),python=sys.version,torch=torch.__version__,cuda_runtime=torch.version.cuda,
                gpu=torch.cuda.get_device_name(dev),capability=[major,minor],compiled_architectures=torch.cuda.get_arch_list(),
                total_vram=torch.cuda.get_device_properties(dev).total_memory,tf32=False)

def idle_gpu():
    if os.name!='posix':raise RuntimeError('Cloud launch requires Linux; CPU selftest is cross-platform')
    # Only real compute processes; do not classify desktop C+G names or terminate software.
    selected=os.environ.get('CUDA_VISIBLE_DEVICES','0').split(',')[0]
    r=subprocess.run(['nvidia-smi','-i',selected,'--query-compute-apps=pid,process_name','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
    assert r.returncode==0,('nvidia-smi process query failed',r.stderr)
    allowed={os.getpid(),os.getppid()};blocked=[]
    for line in r.stdout.splitlines():
        if not line.strip():continue
        first=line.split(',')[0].strip()
        if first.isdigit() and int(first) not in allowed:blocked.append(line)
        elif not first.isdigit():blocked.append(line)
    assert not blocked,'Other/unresolved GPU compute process: '+repr(blocked)

def guard(out,deadline,started,max_job_seconds=3600):
    if time.time()>deadline:raise TimeoutError('Suite deadline reached; partial job is not a completed experiment')
    if time.time()-started>max_job_seconds:raise TimeoutError('Per-job time budget reached')
    if shutil.disk_usage(out).free<20*1024**3:raise RuntimeError('Free disk <20GiB')

class Bank:
    def __init__(self,device,cache_device='auto',target=True):
        self.device=device;self.rows=read(ROOT/'data/manifest.json');self.nbase=2889
        self.features=np.load(ROOT/'data/features.npy',mmap_mode='r',allow_pickle=False)
        assert self.features.shape==(2989,2560,14,14) and self.features.dtype==np.float16
        self.target=np.load(ROOT/'runtime/target_features.npy',mmap_mode='r',allow_pickle=False) if target else None
        if self.target is not None:assert self.target.shape==(100,2560,14,14) and self.target.dtype==np.float16
        free=torch.cuda.mem_get_info()[0] if device.type=='cuda' else 0
        use_gpu=device.type=='cuda' and (cache_device=='cuda' or cache_device=='auto' and free>self.features.nbytes+6*1024**3)
        self.tensor=None
        if use_gpu:
            self.tensor=torch.empty((2989,2560,14,14),device=device,dtype=torch.float16)
            for start in range(0,self.nbase,64):
                end=min(self.nbase,start+64);self.tensor[start:end]=torch.from_numpy(np.array(self.features[start:end])).to(device)
            if target:self.tensor[self.nbase:]=torch.from_numpy(np.array(self.target)).to(device)
        ar=np.load(ROOT/'data/targets.npz',allow_pickle=False)
        self.targets={k:torch.from_numpy(ar[k]).to(device) for k in ar.files}
        self.domain=np.array([r['domain'] for r in self.rows])
    def ids(self,domain,split):return np.array([r['index'] for r in self.rows if r['domain']==domain and r['split']==split],dtype=np.int64)
    def batch(self,ids,kind=None):
        ids=np.asarray(ids,np.int64);ix=torch.as_tensor(ids,device=self.device)
        if self.tensor is not None:f=self.tensor[ix].float()
        else:
            arrays=[self.features[int(i)] if i<self.nbase else self.target[int(i)-self.nbase] for i in ids]
            f=torch.from_numpy(np.stack(arrays)).to(self.device,dtype=torch.float32)
        if kind=='real':
            assert (self.domain[ids]=='real').all()
            t={'labels':self.targets['labels'][ix]}
        elif kind=='source':
            assert (self.domain[ids]=='synthetic').all()
            t={k:v[ix] for k,v in self.targets.items()}
        else:t={}
        return f,t

def prepare_features():
    from encoder import Encoder
    from PIL import Image
    runtime=ROOT/'runtime';runtime.mkdir(exist_ok=True)
    done=runtime/'target_feature_receipt.json';out=runtime/'target_features.npy'
    if done.exists():
        r=read(done);assert r['status']=='PASS' and sha(out)==r['sha256'];return r
    assert not out.exists(),'Unsealed target cache exists; inspect failure; no automatic overwrite/replay'
    env=environment();enc=Encoder(torch.device('cuda:0'))
    rows=[r for r in read(ROOT/'data/manifest.json') if r['domain']=='target']
    a=np.lib.format.open_memmap(out,mode='w+',dtype=np.float16,shape=(100,2560,14,14));count=0
    try:
        for start in range(0,len(rows),4):
            rr=rows[start:start+4];ims=[]
            for r in rr:
                p=ROOT/r['image'];assert sha(p)==r['image_sha256']
                with Image.open(p) as im:ims.append(im.convert('RGB'))
            f=enc.encode(ims).cpu().numpy().astype(np.float16);assert np.isfinite(f).all();a[start:start+len(rr)]=f;count+=len(rr)
            print(f'Frozen official encoder: {count}/100 display images',flush=True)
        a.flush();del a
        r=dict(status='PASS',utc=utc(),new_frozen_encoder_images=count,new_task_optimizer_updates=0,
               sha256=sha(out),environment=env,official_digest=enc.receipt['loaded_vision_tensor_sha256'])
        write(done,r);return r
    except BaseException:
        write(runtime/'target_feature_failure.json',dict(utc=utc(),completed_encoder_images=count,automatic_replay=False));raise
