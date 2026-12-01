import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from datetime import datetime
import ast
import numpy as np,torch
from PIL import Image
from common import ROOT,read,write,sha,binding,utc,state_digest
from network import Model
from worker import train,loss_sum
from infer import extract

class FixtureEncoder:
    """CPU-only deterministic image features, never used in a formal experiment."""
    def encode(self,images,size):
        a=np.stack([np.array(im.convert('RGB').resize((14,14),Image.Resampling.BICUBIC),dtype=np.float32).mean(-1)/255 for im in images])
        base=torch.from_numpy(a)[:,None]
        channels=torch.linspace(.2,2,2560)[None,:,None,None]
        return base*channels+torch.sin(channels*3)*.1

def main():
    torch.set_num_threads(2)
    for p in ROOT.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    c=read(ROOT/'config.json');small={**c,'epochs':1,'batch_size':2,'micro_batch':1,'amp':False}
    rows=read(ROOT/'data/real.json');subset=[next(r for r in rows if r['split']==s and r['label']==y) for s in ['train','validation'] for y in [0,1]]
    run=ROOT/'checks'/('flow_fixture_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));run.mkdir();write(run/'source_binding.json',binding())
    train(run,torch.device('cpu'),small,subset,FixtureEncoder())
    tr=read(run/'Qwen_PPCAM/training_receipt.json');assert tr['fixture_only']
    cp=torch.load(run/'Qwen_PPCAM/final.pt',map_location='cpu',weights_only=False);m=Model(small);m.load_state_dict(cp['model'],strict=True)
    assert state_digest(m)==tr['final_state_sha256']
    z=torch.tensor([[1.,2.],[3.,1.]]);y=torch.tensor([0,1]);w=torch.tensor([.7,1.3])
    full=torch.nn.functional.cross_entropy(z,y,weight=w)
    partial=sum(loss_sum(z[i:i+1],y[i:i+1],w) for i in range(2))/w[y].sum();torch.testing.assert_close(full,partial)
    a=np.zeros((14,14),np.float32);a[5:8,6:9]=1
    assert len(extract(a,440,440)[0])==1 and extract(a*0,440,440)[0]==[]
    saved={str(p.relative_to(run)):sha(p) for p in run.rglob('*.pt')}
    for p in run.rglob('*.pt'):p.unlink()
    write(run/'fixture_receipt.json',{'status':'PASS','utc':utc(),'fixture_only':True,'discarded_CPU_task_updates':tr['counts']['optimization_updates'],
        'official_Qwen_forwards':0,'test_encoder':'deterministic fixture only','formal_updates':0,'checkpoint_sha256':saved,
        'temporary_weights_deleted_after_reload':True,'weighted_CE_accumulation_parity':True})
    write(ROOT/'checks/flow_test_latest.json',{'path':str(run),'status':'PASS','utc':utc()});print('CPU QWEN-INTERFACE FLOW PASS '+str(run),flush=True)

if __name__=='__main__':main()
