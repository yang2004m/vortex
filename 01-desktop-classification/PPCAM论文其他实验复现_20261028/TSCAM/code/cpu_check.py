"""CPU-only source and independent array coupling checks, zero updates."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import json
import traceback
import numpy as np
import torch
from common import ROOT,read_csv,sha,now,write_json
from model_adapter import build_model,ManifestDataset,four_maps


def main():
    assert not torch.cuda.is_available()
    assert not (ROOT/'review/cpu_check.json').exists()
    torch.set_num_threads(2);torch.manual_seed(26);np.random.seed(26)
    cam=ROOT.parent/'CAM'
    for n in ['train_5475.csv','validation_edited603.csv','paired_batches.npy']:assert sha(ROOT/'data'/n)==sha(cam/'data'/n)
    model=build_model().eval()
    assert len(model.blocks)==12 and model.embed_dim==384
    assert all(not hasattr(b,'norm3') and not hasattr(b,'attn2') for b in model.blocks)
    for n in ['deit.py','vision_transformer.py']:assert sha(ROOT/'code/vendor/tscam'/n)==sha(ROOT/'source_snapshot'/n)
    x=torch.randn(2,3,224,224)*.1
    with torch.no_grad():
        _,patches,attention=model.forward_features(x)
        saf=model.head(patches.reshape(2,14,14,384).permute(0,3,1,2).contiguous())
        sa=np.stack([a.numpy() for a in attention]).mean(2).sum(0)[:,0,1:].reshape(2,1,14,14)
        expected=sa*saf.numpy()
        logits,maps=model(x)
        np.testing.assert_allclose(maps.numpy(),expected,rtol=4e-5,atol=3e-6)
        np.testing.assert_allclose(logits.numpy(),saf.numpy().mean((2,3)),rtol=4e-5,atol=3e-6)
    model.train();out=model(x);loss=torch.nn.functional.cross_entropy(out,torch.tensor([0,1]));loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    model.zero_grad(set_to_none=True)
    rows=read_csv(ROOT/'data/train_5475.csv');val=read_csv(ROOT/'data/validation_edited603.csv')
    for row in rows+val:assert sha(row['image_path'])==row['image_sha256']
    inp,_,_=ManifestDataset([rows[0]])[0];assert inp.shape==(3,224,224) and torch.isfinite(inp).all()
    write_json(ROOT/'review/cpu_check.json',{'status':'PASS','time':now(),'CUDA_visible':False,
       'new_optimizer_updates':0,'new_GPU_forwards':0,'synthetic_CPU_backward_no_update':True,
       'pure_spatial_blocks':12,'native_embedding':384,'native_heads':6,'native_map_shape':[14,14],
       'source_runtime_byte_identical':True,'independent_NumPy_attention_semantic_coupling':'PASS',
       'classification_GAP_match':'PASS','all_parameter_gradients_present_finite':True,
       'state_keys':len(model.state_dict()),'optimizer_parameters':len(list(model.parameters())),
       'parameters':sum(p.numel() for p in model.parameters()),'source_images_SHA_verified':5475,'validation_images_SHA_verified':603,
       'train_manifest_sha256':sha(ROOT/'data/train_5475.csv'),'validation_manifest_sha256':sha(ROOT/'data/validation_edited603.csv'),
       'paired_batch_order_sha256':sha(ROOT/'data/paired_batches.npy')})
    print('TSCAM_CPU_PASS zero optimizer updates and zero GPU forwards',flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write_json(ROOT/'review/cpu_check_error.json',{'time':now(),'error':repr(e),'traceback':traceback.format_exc()})
        raise
