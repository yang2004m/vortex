"""Analytical CPU fixtures, no optimizer steps, no CUDA initialization."""
import argparse, os
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
import torch
from common import read, write, ROOT, utc
from model_v1 import LocalizationHead, targets, loss_function, dense_boxes_v1, decode
from vendor.models import dense_boxes, loss_function as old_loss, decode as old_decode

def execute(out):
    torch.set_num_threads(2);torch.manual_seed(26)
    c=read(ROOT/'config.json');checks={}
    rows=[{'boxes':[[160.,170.,245.,280.]]},{'boxes':[]}]
    logits=torch.randn(2,1,14,14,requires_grad=True)
    raw=torch.randn(2,4,14,14,requires_grad=True)
    a,_=loss_function(logits,raw,rows,'baseline',c);b,_=old_loss(logits,raw,rows)
    assert torch.equal(a,b)
    for x,y in zip(decode(logits,raw,'baseline'),old_decode(logits,raw)):
        assert x['score']==y['score'] and x['xyxy']==y['xyxy']
    checks['baseline_exact_loss_and_decode_parity']=True
    heat,idx,boxes,weights,offsets=targets(rows,14,14,torch.device('cpu'))
    assert len(idx)==9 and torch.isclose(weights.sum(),torch.tensor(1.))
    oracle=torch.zeros(2,4,14,14)
    for (i,y,x),gt,offset in zip(idx,boxes,offsets):
        oracle[i,:2,y,x]=offset
        wh=gt[2:]-gt[:2];oracle[i,2:,y,x]=torch.logit(wh)
    decoded=dense_boxes_v1(oracle)
    assert all(torch.allclose(decoded[i,y,x],gt,atol=1e-6) for (i,y,x),gt in zip(idx,boxes))
    checks['all_nine_cells_reconstruct_exact_same_target']=True
    # Demonstrate why expanding assignments without cross-cell offsets is incompatible.
    old=dense_boxes(oracle)
    assert any(not torch.allclose(old[i,y,x],gt,atol=1e-3) for (i,y,x),gt in zip(idx,boxes))
    checks['old_cell_bounded_decoder_cannot_reconstruct_neighbor_targets']=True
    v1,parts=loss_function(logits,raw,rows,'v1',c)
    assert parts['objectness']==old_loss(logits,raw,rows)[1]['objectness']
    checks['v1_score_loss_exactly_unchanged']=True
    v1.backward()
    active=set(tuple(v) for v in torch.nonzero(raw.grad.abs().sum(1)>1e-10).tolist())
    assert active==set(idx) and torch.isfinite(raw.grad).all() and torch.isfinite(logits.grad).all()
    checks['gradient_reaches_exact_nine_regression_cells_no_negative_box_gradient']=True
    edge=[{'boxes':[[0.,0.,12.,14.]]}]
    _,ei,_,ew,_=targets(edge,14,14,torch.device('cpu'))
    assert len(ei)==4 and torch.isclose(ew.sum(),torch.tensor(1.))
    checks['edge_assignments_renormalized']=True
    neglog=torch.randn(1,1,14,14,requires_grad=True);negraw=torch.zeros(1,4,14,14,requires_grad=True)
    loss,parts=loss_function(neglog,negraw,[{'boxes':[]}],'v1',c);loss.backward()
    assert parts['box']==0 and torch.isfinite(loss) and negraw.grad.abs().sum()==0
    checks['negative_only_batch_finite_without_box_supervision']=True
    # Check gradients survive out-of-frame geometry, and output clipping remains bounded.
    beyond=torch.full((1,4,14,14),-1.,requires_grad=True)
    loss,_=loss_function(torch.zeros(1,1,14,14),beyond,edge,'v1',c);loss.backward()
    assert beyond.grad[:,:2].abs().sum()>0
    result=decode(torch.zeros(1,1,14,14),beyond,'v1')[0]['xyxy']
    assert all(0<=v<=440 for v in result)
    checks['out_of_frame_loss_has_offset_gradient_output_only_clip']=True
    # Feature-to-head forward/backward with actual trainable modules, still CPU only.
    head=LocalizationHead(8,27);features=torch.randn(2,8,14,14)
    l,r=head(features);loss,_=loss_function(l,r,rows,'v1',c);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())
    checks['head_cpu_forward_backward']=True
    from pipeline import classify_gpu_processes
    accepted,blocked=classify_gpu_processes([{'pid':1,'type':'C+G'},{'pid':2,'type':'C+G'},{'pid':3,'type':'C+G'},{'pid':4,'type':'C'}],{1:'explorer.exe',2:'python.exe',4:'chrome.exe'})
    assert [p['pid'] for p in accepted]==[1] and [p['pid'] for p in blocked]==[2,3,4]
    checks['gpu_guard_blocks_python_unresolved_and_pure_compute_processes']=True
    from reports import decoded_np,diagnostic
    for variant in ['baseline','v1']:
        for i in range(len(raw)):
            score,box=decoded_np(logits[i,0].detach().numpy(),raw[i].detach().numpy(),variant)
            actual=decode(logits.detach(),raw.detach(),variant)[i]
            assert abs(score-actual['score'])<1e-6 and torch.allclose(torch.tensor(box),torch.tensor(actual['xyxy'],dtype=torch.float64),atol=2e-4,rtol=0)
    checks['independent_numpy_decode_matches_both_variants']=True
    d=diagnostic([{'known_boxes':[[10,10,20,20]],'candidate':{'xyxy':[10,10,20,20],'score':.1},'output_present':False},
                  {'known_boxes':[],'candidate':{'xyxy':[10,10,20,20],'score':.9},'output_present':True}])
    assert d['matched_known_boxes_at_frozen_threshold']==0 and d['top1_matches_ignoring_score_diagnostic_only']==1 and d['f1'] is None
    checks['partial_annotations_never_produce_full_real_f1']=True
    receipt={'utc':utc(),'status':'PASS','checks':checks,'device':'cpu','gpu_forward_images':0,
             'formal_updates':0,'cpu_fixture_optimizer_steps':0,'head_cpu_forward_images':2,
             'scope':'analytical and gradient fixtures; not a GPU runtime or performance test'}
    write(out,receipt);print('CPU SELFTEST PASS: '+str(out),flush=True)
    return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);execute(Path(p.parse_args().out))
