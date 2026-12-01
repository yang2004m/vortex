"""Prove vectorized CPU first-valid selection matches the original stable loop."""
from pathlib import Path
import os,sys,unittest
ROOT=Path(__file__).resolve().parent
if os.name=='nt':os.environ['AURORA_BASE']=str(ROOT.parent/'B方案_云端完整消融_20261104/aurora_b_cloud')
import torch,numpy as np
from cloud_infer import decode,boxes,valid_grid
class Decode(unittest.TestCase):
    def test_matches_original_including_ties_degenerate_and_aspect(self):
        torch.manual_seed(261106);n=12
        o=dict(boxes=torch.randn(n,4,14,14),objectness=torch.randn(n,1,14,14),P=torch.rand(n,14,14),class_score=torch.linspace(-2,2,n))
        o['objectness'][0].fill_(-20);o['objectness'][1].fill_(0);o['objectness'][2,0,7,7]=100;o['boxes'][2,0,7,7]=100
        rows=[dict(key=str(i),dataset='fixture',image_sha256='fixture',width=1024 if i%2 else 440,height=512 if i%2 else 440) for i in range(n)]
        for bounded in [False,True]:
            cfg=dict(bounded_offsets=bounded);actual,raw=decode(o,cfg,rows)
            bb=boxes(o['boxes'],cfg).reshape(n,196,4).clamp(0,1);ss=o['objectness'].sigmoid().flatten(1).masked_fill(~valid_grid(torch.device('cpu'))[None],-1)
            for i,r in enumerate(rows):
                expect=[]
                for k in torch.argsort(ss[i],descending=True,stable=True).tolist():
                    if float(ss[i,k])<.3:break
                    q=bb[i,k]
                    if q[2]>q[0] and q[3]>q[1]:expect=[k];break
                self.assertEqual([p['grid_index'] for p in actual[i]['predictions']],expect)
                if expect:np.testing.assert_allclose(actual[i]['predictions'][0]['xyxy'],bb[i,expect[0]].numpy()*[r['width'],r['height'],r['width'],r['height']],rtol=0,atol=.0001)
            self.assertEqual(raw['boxes_normalized_xyxy'].shape,(n,196,4))
if __name__=='__main__':unittest.main()
