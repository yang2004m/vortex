"""Meaningful metric, coordinate decoding, gradient and checkpoint fixtures. CPU only."""
import tempfile
from pathlib import Path
import torch
import numpy as np
from metrics import counts, evaluate, select_threshold
from models import LocalizationHead, dense_boxes, loss_function, decode
from common import ROOT

def main():
    torch.set_num_threads(2)
    assert counts([],[])==(0,0,0)
    assert counts([],[[0,0,10,10]])==(0,0,1)
    assert counts([[0,0,10,10]],[])==(0,1,0)
    assert counts([[0,0,10,10],[0,0,10,10]],[[0,0,10,10]])==(1,1,0)
    assert counts([[0,0,10,10]],[[10,0,20,10]])==(0,1,1)
    row={'id':'x','family':'s_curve','difficulty':0,'brightness':'dim','ground_truth':[[0,0,10,10]],
        'predictions':[{'score':.6,'xyxy':[0,0,10,10]}]}
    negative={**row,'id':'n','ground_truth':[],'predictions':[{'score':.4,'xyxy':[1,1,9,9]}]}
    assert evaluate([row,negative],.5)['f1']==1.
    assert evaluate([row,negative],.3)['fp']==1
    assert select_threshold([row,negative],[.3,.5,.8])['score_threshold']==.5
    raw=torch.zeros(1,4,14,14)
    boxes=dense_boxes(raw)
    assert boxes.shape==(1,14,14,4)
    assert torch.allclose(boxes[0,7,7],torch.tensor([7.5/14-.25,7.5/14-.25,7.5/14+.25,7.5/14+.25]))
    head=LocalizationHead(16)
    optimizer=torch.optim.AdamW(head.parameters(),lr=.001)
    features=torch.randn(2,16,14,14)
    rows=[{'boxes':[[100,100,240,260]]},{'boxes':[]}]
    before=head.objectness.weight.detach().clone()
    out=head(features)
    loss,parts=loss_function(*out,rows)
    loss.backward(); optimizer.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before,head.objectness.weight)
    # Checkpoint round trip must preserve continuous scores/coordinates, not just dimensions.
    (ROOT/'test_artifacts').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT/'test_artifacts') as folder:
        p=Path(folder)/'head.pt'
        torch.save(head.state_dict(),p)
        restored=LocalizationHead(16)
        restored.load_state_dict(torch.load(p,weights_only=True))
        a=head(features); b=restored(features)
        assert all(torch.equal(x,y) for x,y in zip(a,b))
        assert decode(*a)==decode(*b)
    print('PASS: localization empty/duplicate/boundary fixtures, validation-only threshold selection, original-coordinate decoding, real gradient update, exact checkpoint reload.')

if __name__=='__main__':
    main()
