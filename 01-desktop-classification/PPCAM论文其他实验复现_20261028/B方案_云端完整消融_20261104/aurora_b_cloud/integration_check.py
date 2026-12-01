"""Small synthetic CPU fixtures exercise the actual worker and report pipeline."""
import argparse,time,tempfile,copy
from pathlib import Path
import numpy as np,torch
from common import ROOT,read,write,utc
from selftest import fixture
from experiments import configurations
from worker import train
from report import build
class FakeBank:
    def __init__(self):
        self.device=torch.device('cpu');self.f,self.t=fixture(self.device)
        self.rows=[r for r in read(ROOT/'data/manifest.json') if r['domain']=='target'][:2]
    def ids(self,domain,split):return np.arange(1536 if domain=='synthetic' and split=='train' else 415 if domain=='real' and split=='train' else 93 if domain=='real' else 384)
    def batch(self,ids,kind=None):
        i=torch.as_tensor(np.asarray(ids)%2,dtype=torch.long);f=self.f[i]
        return f,{'labels':self.t['labels'][i]} if kind=='real' else {k:v[i] for k,v in self.t.items()} if kind=='source' else {}
def main(output):
    root=Path(output).parent/('flow_fixture_'+time.strftime('%Y%m%d_%H%M%S'));root.mkdir(exist_ok=False)
    jobs=[];details=[]
    for key in ['B11','SOURCE_ONLY','PRETRAIN0','SOURCE_CONTINUE']:
        job=copy.deepcopy(next(r for r in configurations() if r['id']==key));job.update(seed=26,job=key+'_CPU_FIXTURE')
        if job['config']['source_epochs']:job['config']['source_epochs']=1
        if job['config']['real_epochs']:job['config']['real_epochs']=1
        jobs.append(job);out=root/job['job'];train(job,out,time.time()+600,fixture_bank=FakeBank())
        tr=read(out/'training_receipt.json');assert tr['fixture_only']
        assert tr['counts']['optimizer_updates']==(2 if key in ['SOURCE_ONLY','PRETRAIN0'] else 4)
        assert read(out/'completion_receipt.json')['fixture_only']
        if key=='SOURCE_ONLY':assert torch.load(out/'final.pt',map_location='cpu',weights_only=False)['phase']=='source'
        details.append({'id':key,'discarded_cpu_updates':tr['counts']['optimizer_updates']})
    write(root/'plan.json',jobs);build(root)
    assert (root/'review/index.html').exists() and len(read(root/'review/summary.json'))==4
    write(output,dict(status='PASS',utc=utc(),fixture_only=True,details=details,formal_updates=0,new_gpu_forwards=0,source_only_phase_preserved=True,report_created=True))
    print('CPU INTEGRATION PASS',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);main(p.parse_args().output)
