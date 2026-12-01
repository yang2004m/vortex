from pathlib import Path
import numpy as np,torch
from .common import ROOT,read,sha,resolve_asset_root

class Bank:
    def __init__(self,assets=None,device='cuda',cache_device='auto',include_target=False):
        self.root=resolve_asset_root(assets);self.device=torch.device(device);self.rows=read(self.root/'data/manifest.json')
        self.features=np.load(self.root/'data/features.npy',mmap_mode='r',allow_pickle=False)
        self.missing=set(read(self.root/'data/missing_features.json'));self.nbase=min(self.missing) if self.missing else len(self.rows)
        assert self.features.shape==(len(self.rows),2560,14,14) and self.features.dtype==np.float16
        assert self.missing==set(range(self.nbase,len(self.rows)))
        assert all(r['domain']=='target' for r in self.rows[self.nbase:])
        self.target=None
        if include_target:
            r=read(ROOT/'target_cache/receipt.json');path=ROOT/'target_cache/features.npy'
            assert r['status']=='PASS' and sha(path)==r['features_sha256'];self.target=np.load(path,mmap_mode='r',allow_pickle=False)
            assert self.target.shape==(len(self.missing),2560,14,14)
        self.tensor=None
        required=self.nbase*2560*196*2
        free=torch.cuda.mem_get_info(self.device)[0] if self.device.type=='cuda' else 0
        use_cuda=self.device.type=='cuda' and (cache_device=='cuda' or cache_device=='auto' and free>required+6*1024**3)
        if use_cuda:
            self.tensor=torch.empty((self.nbase,2560,14,14),device=self.device,dtype=torch.float16)
            for start in range(0,self.nbase,32):self.tensor[start:start+32]=torch.from_numpy(np.array(self.features[start:min(start+32,self.nbase)])).to(self.device)
        ar=np.load(self.root/'data/targets.npz',allow_pickle=False);self.targets={k:torch.from_numpy(ar[k]).to(self.device) for k in ar.files}
        receipt=read(ROOT/'prepared/preparation_receipt.json');assert sha(ROOT/'prepared/semantic_targets.npz')==receipt['targets_sha256']
        ar=np.load(ROOT/'prepared/semantic_targets.npz',allow_pickle=False)
        self.semantic={k:torch.from_numpy(ar[k]).to(self.device) for k in ar.files}
        self.domains=np.asarray([r['domain'] for r in self.rows])
    def ids(self,domain,split):return np.asarray([r['index'] for r in self.rows if r['domain']==domain and r['split']==split],dtype=np.int64)
    def batch(self,ids,kind=None):
        ids=np.asarray(ids,dtype=np.int64);ix=torch.as_tensor(ids,device=self.device)
        if np.any(ids>=self.nbase) and self.target is None:raise RuntimeError('Missing target feature rows; build the signed target cache before inference.')
        if self.tensor is not None and np.all(ids<self.nbase):f=self.tensor[ix].float()
        else:f=torch.from_numpy(np.stack([self.features[int(i)] if i<self.nbase else self.target[int(i)-self.nbase] for i in ids])).to(self.device,dtype=torch.float32)
        assert torch.isfinite(f).all()
        if kind=='real':
            assert (self.domains[ids]=='real').all();t={'labels':self.targets['labels'][ix]}
        elif kind=='source':
            assert (self.domains[ids]=='synthetic').all();t={k:v[ix] for k,v in self.targets.items()};t.update({k:v[ix] for k,v in self.semantic.items()})
        else:t={}
        return f,t

def prototype_bank(bank='morphology',fixture=None):
    prompts=read(ROOT/'prompts.json');groups=[p['target'] for p in prompts['prototypes']]
    if fixture is not None:return torch.as_tensor(fixture,dtype=torch.float32),groups
    r=read(ROOT/'text_cache/receipt.json');assert r['status']=='PASS' and not r['fixture_only'] and r['prompts_sha256']==sha(ROOT/'prompts.json')
    p=ROOT/'text_cache'/f'{bank}.npy';assert sha(p)==r['cache_sha256'][bank]
    return torch.from_numpy(np.load(p,allow_pickle=False)),groups
