"""No CUDA visibility, no optimizer steps; verify method math before GPU is free."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import sys
import ast
import json
import traceback
import numpy as np
import torch
from common import ROOT,now,sha,read_csv,write_json
from model_adapter import build_model,ManifestDataset,loss_from_outputs,four_maps,normalize_resize_and_boxes


def mark(stage,**fields):
    with (ROOT/'review/cpu_check_events.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps({'time':now(),'stage':stage,**fields})+'\n');f.flush();os.fsync(f.fileno())


def numpy_softmargin(logits,target):
    a=np.asarray(logits,dtype=np.float64);t=np.asarray(target,dtype=np.float64)
    return np.logaddexp(0,-a*(2*t-1)).mean()


def main():
    mark('process_start',pid=os.getpid(),CUDA_VISIBLE_DEVICES=os.environ.get('CUDA_VISIBLE_DEVICES'),CUDA_available=torch.cuda.is_available())
    assert not torch.cuda.is_available()
    assert not (ROOT/'review/cpu_check.json').exists(),'Do not repeat completed CPU check'
    torch.set_num_threads(2);torch.manual_seed(26);np.random.seed(26)
    rows=read_csv(ROOT/'data/train_5475.csv');val=read_csv(ROOT/'data/validation_edited603.csv')
    template=ROOT.parent/'CAM'
    for name in ['train_5475.csv','validation_edited603.csv','paired_batches.npy']:
        assert sha(ROOT/'data'/name)==sha(template/'data'/name)
    for r in rows+val:assert sha(r['image_path'])==r['image_sha256']
    mark('source_SHA_verified',train=5475,validation=603)
    source=ROOT/'source_snapshot/official_wsol/method/bcam.py'
    module=ast.parse(source.read_text(encoding='utf-8-sig'))
    fn=next(x for x in module.body if isinstance(x,ast.FunctionDef) and x.name=='get_loss')
    fixture_source=ast.unparse(fn).replace('nn.CrossEntropyLoss().cuda()','nn.CrossEntropyLoss()')
    ns={'torch':torch,'F':torch.nn.functional,'nn':torch.nn,'make_variable':lambda x:x}
    exec(compile(fixture_source,'pinned_author_loss_CPU_fixture','exec'),ns)
    logits={k:torch.randn(3,2,requires_grad=True) for k in ['logits','logits_back','logits_rev','logits_back_rev']}
    y=torch.tensor([0,1,0]);loss,parts=loss_from_outputs(logits,y)
    author=ns['get_loss'](logits,y,rate_ff=1,rate_fb=.3,rate_bf=.3,rate_bb=.2)
    assert torch.equal(loss,author)
    mark('unweighted_exact_author_loss_match')
    a=logits['logits'].detach().numpy().astype(np.float64);m=a.max(1);ce=np.log(np.exp(a-m[:,None]).sum(1))+m-a[np.arange(3),y.numpy()]
    onehot=np.eye(2)[y.numpy()];expected={'loss_ff':ce.mean(),
      'loss_fb':numpy_softmargin(logits['logits_rev'].detach().numpy(),1-onehot),
      'loss_bf':numpy_softmargin(logits['logits_back'].detach().numpy(),np.ones_like(onehot)),
      'loss_bb':numpy_softmargin(logits['logits_back_rev'].detach().numpy(),np.zeros_like(onehot))}
    for k,v in expected.items():np.testing.assert_allclose(parts[k].item(),v,rtol=2e-6,atol=2e-6)
    weights=torch.tensor([5475/(2*2382),5475/(2*3093)],dtype=torch.float32)
    _,weighted=loss_from_outputs(logits,y,weights)
    np.testing.assert_allclose(weighted['loss_ff'].item(),np.average(ce,weights=weights[y].numpy()),rtol=2e-6)
    mark('NumPy_four_terms_and_weighted_CE_match')
    mark('build_model_start')
    model=build_model().train()
    mark('build_model_complete')
    assert not model.aggregator_A.weight.detach().count_nonzero() and not model.aggregator_B.weight.detach().count_nonzero()
    x=torch.randn(2,3,224,224)*.1
    mark('synthetic_CPU_forward_start',batch=2)
    output=model(x);objective,components=loss_from_outputs(output,torch.tensor([0,1]),weights)
    mark('synthetic_CPU_forward_complete',objective=objective.item())
    assert torch.isfinite(objective)
    objective.backward()
    mark('synthetic_CPU_backward_complete',optimizer_updates=0)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.zero_grad(set_to_none=True);model.eval()
    with torch.no_grad():
        cls,maps,_=four_maps(model,x,1)
        assert cls.shape==(2,2)
        assert all(z.shape==(2,1,28,28) and torch.isfinite(z).all() for z in maps.values())
        assert torch.equal(maps['BCAM_binary_mask'],(maps['BCAM_object_score']>maps['BCAM_background_score']).to(torch.uint8))
    _,allone=normalize_resize_and_boxes(np.ones((28,28),dtype=np.uint8),440,440)
    _,allzero=normalize_resize_and_boxes(np.zeros((28,28),dtype=np.uint8),440,440)
    assert allone==[{'xyxy':[0.,0.,440.,440.],'area_pixels':193600}] and not allzero
    ds=ManifestDataset([rows[0]]);real,_,_=ds[0];assert real.shape==(3,224,224) and torch.isfinite(real).all()
    r={'status':'PASS','time':now(),'CUDA_visible':False,'new_optimizer_updates':0,'new_GPU_forwards':0,
       'synthetic_CPU_forward_batch':2,'synthetic_CPU_backward_no_update':True,'source_images_SHA_verified':5475,'validation_images_SHA_verified':603,
       'official_loss_CPU_placement_only_fixture_sha256':__import__('hashlib').sha256(fixture_source.encode()).hexdigest(),
       'unweighted_loss_exact_author_formula_match':True,'four_loss_terms_NumPy_match':True,'weighted_primary_CE_NumPy_match':True,
       'all_parameter_gradients_present_finite':True,'zero_initialized_aggregators':True,
       'binary_allones_and_allzeros_not_minmax_collapsed':True,
       'state_keys':len(model.state_dict()),'optimizer_parameters':len(list(model.parameters())),
       'parameters':sum(p.numel() for p in model.parameters()),'native_map_shape':[28,28],
       'train_manifest_sha256':sha(ROOT/'data/train_5475.csv'),'validation_manifest_sha256':sha(ROOT/'data/validation_edited603.csv'),
       'paired_batch_order_sha256':sha(ROOT/'data/paired_batches.npy'),
       'runtime_compatibility_diff_sha256':sha(ROOT/'review/vendor_compatibility.diff'),
       'pretraining':'none, fresh initialization fixed before outcomes; differs from author ImageNet-pretrained condition'}
    write_json(ROOT/'review/cpu_check.json',r);print(json.dumps(r,ensure_ascii=False),flush=True)
    mark('success')


if __name__=='__main__':
    try:main()
    except BaseException as e:
        mark('error',error=repr(e),traceback=traceback.format_exc())
        raise
