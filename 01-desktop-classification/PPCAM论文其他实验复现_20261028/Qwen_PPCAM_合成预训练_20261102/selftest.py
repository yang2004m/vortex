import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,numpy as np
from network import Model,valid_grid
from losses import source_loss,balanced_map
from metrics import matching,map_boxes
from common import ROOT,read,write,utc,binding
def run():
    torch.set_num_threads(2);c=read(ROOT/'config.json');results=[]
    for arm in c['arms']:
        m=Model(arm);x=torch.randn(4,2560,14,14);out=m(x)
        rows=[{'boxes':[],'mask':None,'present':False} for _ in range(4)]
        loss,parts=source_loss(out,rows,c,pair=arm=='SP');assert torch.isfinite(loss)
        loss.backward()
        assert m.pattern.weight.grad is not None and torch.isfinite(m.pattern.weight.grad).all()
        if arm!='B':assert m.blocks[0].cqkv.weight.grad is not None and m.blocks[0].cqkv.weight.grad.abs().sum()>0
        assert (out['R']<=out['P']+1e-6).all()
        if arm in ['S','SP']:assert (out['R']>=.2*out['P']-1e-6).all()
        m.eval();a=m(x)['R'];m.train();b=m(x)['R'];assert torch.equal(a,b)
        results.append({'arm':arm,'finite_negative_loss':float(loss),'psam_training_grad':arm!='B','parameters':sum(p.numel() for p in m.parameters())})
    assert matching([[0,0,10,10],[0,0,10,10]],[[0,0,10,10]])==1
    assert matching([[0,0,10,10]],[[20,20,30,30]])==0
    assert map_boxes(np.zeros((14,14)),.5)==[]
    assert len(map_boxes(np.ones((14,14))*.6,.5))==1
    mat=np.array([[.9,.6],[.8,.1]])
    from scipy.optimize import linear_sum_assignment
    v=mat>=.5;a,b=linear_sum_assignment(-(v*3+mat*v));assert int(v[a,b].sum())==2
    target=torch.zeros(2,1,14,14);target[:,:,5:8,5:8]=1
    z=balanced_map(torch.ones_like(target)*.5,target,valid_grid(torch.device('cpu')));assert torch.isfinite(z)
    write(ROOT/'checks/selftest.json',{'utc':utc(),'status':'CPU_PASS','checks':results,'new_gpu_forwards':0,'new_optimization':0,'source_binding':binding(),
        'scope':'training path, channel gradients, soft gate bound, empty targets, deterministic maps, cardinality matching'})
    print('CPU SELFTEST PASS',flush=True)
if __name__=='__main__':run()
