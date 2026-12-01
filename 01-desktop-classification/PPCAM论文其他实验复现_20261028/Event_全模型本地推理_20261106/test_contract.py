"""CPU contract checks for native coordinates, empty boxes and independent classes."""
import unittest
import torch
from infer import decode

class Contract(unittest.TestCase):
    def output(self):
        return dict(objectness=torch.full((1,1,14,14),-20.),boxes=torch.zeros((1,4,14,14)),P=torch.zeros((1,14,14)),class_score=torch.tensor([-3.]))
    def row(self,w=1024,h=1024):return [dict(key='fixture',sha256='fixture',width=w,height=h)]
    def test_empty_preserved(self):
        r,_=decode(self.output(),dict(bounded_offsets=False),self.row());self.assertEqual(r[0]['predictions'],[])
    def test_native_xyxy_and_independent_class(self):
        o=self.output();o['objectness'][0,0,7,7]=3
        r,a=decode(o,dict(bounded_offsets=False),self.row(1024,512));p=r[0]['predictions'][0]
        self.assertEqual(r[0]['predicted_label'],0);self.assertEqual(p['grid_index'],105)
        for v,q,s in zip(p['xyxy'],p['normalized_xyxy'],[1024,512,1024,512]):self.assertAlmostEqual(v,q*s,places=4)
        self.assertEqual(a['boxes_normalized_xyxy'].shape,(1,196,4))
    def test_invalid_highest_falls_through(self):
        o=self.output();o['objectness'][0,0,7,7]=6;o['objectness'][0,0,7,8]=4
        o['boxes'][0,0,7,7]=100
        r,_=decode(o,dict(bounded_offsets=False),self.row());self.assertEqual(r[0]['predictions'][0]['grid_index'],106)
    def test_outside_circular_valid_grid_ignored(self):
        o=self.output();o['objectness'][0,0,0,0]=100
        r,_=decode(o,dict(bounded_offsets=False),self.row());self.assertEqual(r[0]['predictions'],[])
    def test_threshold_is_fixed(self):
        o=self.output();o['objectness'][0,0,7,7]=torch.logit(torch.tensor(.29))
        r,_=decode(o,dict(bounded_offsets=False),self.row());self.assertEqual(r[0]['predictions'],[])

if __name__=='__main__':unittest.main()
