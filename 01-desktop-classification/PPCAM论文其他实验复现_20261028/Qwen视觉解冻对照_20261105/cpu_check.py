import copy,json,unittest
import torch
from protocol import rows,active
from online import LoRALinear,source_micro_loss,configure
from model import Model,source_loss

class Tests(unittest.TestCase):
    def test_protocol(self):
        jobs=rows();self.assertEqual(len(jobs),27);self.assertEqual(len({x['job'] for x in jobs}),27)
        for c in jobs:
            self.assertFalse(active(c,'source',1));self.assertFalse(active(c,'source',2))
        u={c['id']:c for c in jobs if c['seed']==26}
        self.assertFalse(active(u['U7'],'adapt',1));self.assertTrue(active(u['U7'],'source',3))
        self.assertFalse(active(u['U8'],'source',3));self.assertTrue(active(u['U8'],'adapt',1))
    def test_visual_lora(self):
        torch.manual_seed(7);base=torch.nn.Linear(12,16);x=torch.randn(5,12);expected=base(x).detach()
        layer=LoRALinear(base,8);torch.testing.assert_close(layer(x),expected)
        layer(x).square().mean().backward();self.assertIsNone(base.weight.grad)
        self.assertGreater(float(layer.lora_B.grad.abs().sum()),0)
    def test_source_accumulation(self):
        torch.set_num_threads(2);c=rows()[0]['task'];m=Model(c,26);other=copy.deepcopy(m);f=torch.randn(4,2560,14,14)*.1
        t=dict(positive=torch.tensor([False,True,False,True]),labels=torch.tensor([0,1,0,1]),
            boxes=torch.tensor([[0.,0,0,0],[.2,.3,.5,.7],[0,0,0,0],[.4,.4,.7,.8]]),
            mask_curve=torch.zeros(4,14,14),mask_box=torch.zeros(4,14,14))
        t['mask_curve'][1,4:8,3:6]=1;t['mask_curve'][3,6:10,6:9]=1
        full,_=source_loss(m(f),t,c);full.backward();value=0.
        for i in range(4):
            sub={k:v[i:i+1] for k,v in t.items()};loss,_=source_micro_loss(other(f[i:i+1]),sub,c,2,4);loss.backward();value+=float(loss)
        self.assertAlmostEqual(float(full),value,places=4)
        for (n,p),(n2,q) in zip(m.named_parameters(),other.named_parameters()):
            if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=2e-5,rtol=5e-4,msg=n)

if __name__=='__main__':unittest.main()
