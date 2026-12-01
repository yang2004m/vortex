"""Check the author MSE broadcast and declared correction without CUDA or updates."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import json
import traceback
import warnings
import numpy as np
import torch
from common import ROOT,read_csv,sha,now,write_json
from model_adapter import build_model,ManifestDataset,loss_from_outputs,four_maps


def main():
    assert not torch.cuda.is_available()
    assert not (ROOT/'review/cpu_check.json').exists()
    torch.set_num_threads(2);torch.manual_seed(26);np.random.seed(26)
    cam=ROOT.parent/'CAM'
    for n in ['train_5475.csv','validation_edited603.csv','paired_batches.npy']:assert sha(ROOT/'data'/n)==sha(cam/'data'/n)
    label=torch.stack([torch.zeros(14,14),torch.ones(14,14)])
    pred=label.unsqueeze(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');original=torch.nn.functional.mse_loss(pred,label)
    fixed=torch.nn.functional.mse_loss(pred,label.unsqueeze(1))
    assert original.item()==.5 and fixed.item()==0 and caught
    write_json(ROOT/'review/MSE_dimension_fixture.json',{'time':now(),'source_file_sha256':sha(ROOT/'source_snapshot/models.py'),
      'original_pred_shape':[2,1,14,14],'original_target_shape':[2,14,14],'original_broadcast_shape':[2,2,14,14],
      'matching_per_image_prediction':True,'original_MSE':.5,'corrected_MSE':0.,
      'correction':'target.unsqueeze(1), no value or gradient-path detach change','optimizer_updates':0,'GPU_forwards':0,
      'observed_warning':[str(w.message) for w in caught],'runtime_diff_sha256':sha(ROOT/'review/author_runtime.diff')})
    model=build_model().train();x=torch.randn(2,3,224,224)*.1;y=torch.tensor([0,1])
    out=model(x);target_before=model.attn_map.detach().clone();prediction_before=model.pre_map
    expected=np.square(prediction_before.detach().numpy()[:,0]-target_before.numpy()).mean()
    loss,parts=loss_from_outputs(out,y)
    np.testing.assert_allclose(parts['loss_ocm_alignment'].item(),expected,rtol=3e-6,atol=3e-6)
    terms=torch.stack(list(parts.values()));awl=model.AutomaticWeightedLoss.params
    independent=(.5/awl.square()*terms+torch.log1p(awl.square())).sum()
    torch.testing.assert_close(loss,independent,rtol=2e-6,atol=2e-6)
    assert torch.isfinite(loss)
    loss.backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.zero_grad(set_to_none=True);model.eval()
    with torch.no_grad():
        logits,maps,_=four_maps(model,x,1)
        assert logits.shape==(2,2) and all(a.shape==(2,1,14,14) and torch.isfinite(a).all() for a in maps.values())
    rows=read_csv(ROOT/'data/train_5475.csv');val=read_csv(ROOT/'data/validation_edited603.csv')
    for row in rows+val:assert sha(row['image_path'])==row['image_sha256']
    real,_,_=ManifestDataset([rows[0]])[0];assert real.shape==(3,224,224) and torch.isfinite(real).all()
    write_json(ROOT/'review/cpu_check.json',{'status':'PASS','time':now(),'CUDA_visible':False,'new_optimizer_updates':0,'new_GPU_forwards':0,
       'synthetic_CPU_backward_no_update':True,'author_original_MSE_cross_sample_broadcast_confirmed':True,
       'corrected_alignment_NumPy_per_image_match':True,'four_term_automatic_weighted_loss_match':True,
       'all_parameter_gradients_present_finite':True,'CSM':True,'OCM':True,'OCM_learning_map_layers':9,
       'native_map_shape':[14,14],'state_keys':len(model.state_dict()),'optimizer_parameters':len(list(model.parameters())),
       'parameters':sum(p.numel() for p in model.parameters()),'source_images_SHA_verified':5475,'validation_images_SHA_verified':603,
       'train_manifest_sha256':sha(ROOT/'data/train_5475.csv'),'validation_manifest_sha256':sha(ROOT/'data/validation_edited603.csv'),
       'paired_batch_order_sha256':sha(ROOT/'data/paired_batches.npy'),'runtime_diff_sha256':sha(ROOT/'review/author_runtime.diff'),
       'reproduction_label':'dimension-corrected author CATR adaptation, not unmodified official execution'})
    print('CATR_CPU_PASS; original cross-sample MSE confirmed and corrected per image; zero optimizer updates/GPU forwards',flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write_json(ROOT/'review/cpu_check_error.json',{'time':now(),'error':repr(e),'traceback':traceback.format_exc()})
        raise
