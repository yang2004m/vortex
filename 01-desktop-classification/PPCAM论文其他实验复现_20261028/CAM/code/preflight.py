"""CPU provenance plus three discarded synthetic GPU updates; no formal run."""
import copy
import csv
import json
import os
import random
import sys
import time
import traceback
from pathlib import Path
import numpy as np
import torch
from common import ROOT, now, read_csv, sha, write_json, seed_all
from model_adapter import build_model, ManifestDataset, four_maps


def rng():
    return (random.getstate(),np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state_all())


def restore_rng(s):
    random.setstate(s[0]);np.random.set_state(s[1]);torch.set_rng_state(s[2]);torch.cuda.set_rng_state_all(s[3])


def main():
    torch.set_num_threads(4)
    assert not (ROOT/'review/gpu_preflight.json').exists(), 'Do not repeat completed preflight'
    seed_all(26)
    train=read_csv(ROOT/'data/train_5475.csv');val=read_csv(ROOT/'data/validation_edited603.csv')
    old=ROOT.parents[1]/'PPCAM原方案复现_20261027'
    assert len(train)==5475 and len(val)==603
    for rel,rows in [('data/train_5475.csv',train),('data/validation_edited603.csv',val)]:
        assert sha(ROOT/rel)==sha(old/rel)
        for row in rows:assert sha(row['image_path'])==row['image_sha256']
    # Reuse the exact completed PPCAM batch identities. No new draw or re-selection.
    by_id={r['source_id']:i for i,r in enumerate(train)}
    batches=[]
    for line in (old/'results/events.jsonl').open(encoding='utf-8'):
        e=json.loads(line)
        if e['event']=='batch_start':batches.append([by_id[s] for s in e['source_ids']])
    a=np.asarray(batches,dtype=np.int16).reshape(100,684,8)
    assert all(len(set(x.flatten().tolist()))==5472 for x in a)
    np.save(ROOT/'data/paired_batches.npy',a,allow_pickle=False)
    x,y,_=ManifestDataset([train[0]])[0]
    assert x.shape==(3,224,224) and torch.isfinite(x).all()
    model=build_model().eval()
    historical=ROOT.parents[1]/'classification/result/aurora_resnet_cam/resnet_cam_resnet18_aurora_20251212_180713_best.pth'
    weights=torch.load(historical,map_location='cpu',weights_only=True)
    model.load_state_dict(weights,strict=True)
    with torch.no_grad():
        feat=model.features(x[None]);cam=model.cam_conv(feat);logits=model(x[None])
        numpy_map=np.einsum('kc,bchw->bkhw',model.cam_conv.weight.detach().numpy()[:,:,0,0],feat.numpy())
        np.testing.assert_allclose(numpy_map,cam.numpy(),rtol=3e-5,atol=3e-5)
        np.testing.assert_allclose(numpy_map.mean((2,3)),logits.numpy(),rtol=3e-5,atol=3e-5)
    cpu={'status':'PASS','time':now(),'train_SHA_verified':5475,'validation_SHA_verified':603,
         'train_manifest_sha256':sha(ROOT/'data/train_5475.csv'),'validation_manifest_sha256':sha(ROOT/'data/validation_edited603.csv'),
         'historical_weight_key_compatibility':'strict load PASS; original missing custom forward behavior not claimed recovered',
         'historical_checkpoint_sha256':sha(historical),'historical_checkpoint_used_for_formal_initialization':False,
         'CAM_numpy_linear_weighting_and_GAP':'PASS','state_keys':len(model.state_dict()),
         'optimizer_parameters':len(list(model.parameters())),
         'parameters':sum(p.numel() for p in model.parameters()),'feature_shape':list(feat.shape),
         'paired_batch_order_sha256':sha(ROOT/'data/paired_batches.npy'),'real_preflight_optimizer_updates':0}
    write_json(ROOT/'review/cpu_check.json',cpu)
    del model,weights,feat,cam,logits
    seed_all(26)
    model=build_model().cuda().train()
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05)
    scaler=torch.amp.GradScaler('cuda')
    torch.cuda.reset_peak_memory_stats()
    updates=0;attempts=[]

    def step(label):
        nonlocal updates
        opt.zero_grad(set_to_none=True)
        inp=torch.randn(8,3,224,224,device='cuda')*.5
        target=torch.arange(8,device='cuda')%2
        started=time.monotonic()
        with torch.autocast('cuda',dtype=torch.float16):
            out=model(inp);loss=torch.nn.functional.cross_entropy(out,target)
        assert torch.isfinite(loss)
        scaler.scale(loss).backward();s=scaler.get_scale();scaler.step(opt);scaler.update()
        torch.cuda.synchronize();success=scaler.get_scale()>=s
        updates+=int(success)
        attempts.append({'time':now(),'label':label,'synthetic':True,'updated':success,'loss':loss.item(),
                         'scale_before':s,'scale_after':scaler.get_scale(),'seconds':time.monotonic()-started})
        write_json(ROOT/'review/preflight_attempts.json',{'attempts':attempts,'actual_synthetic_updates':updates})
        return success

    while not step('first_success'):
        assert len(attempts)<=12,'AMP fixture skip budget'
    checkpoint=copy.deepcopy({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'rng':rng()})
    fixture=ROOT/'review/discarded_preflight_full_state.pt';torch.save(checkpoint,fixture)
    # The next successful update and its explicit synthetic restoration replay count separately.
    while True:
        replay_start=copy.deepcopy({'model':model.state_dict(),'optimizer':opt.state_dict(),'scaler':scaler.state_dict(),'rng':rng()})
        if step('next_step_reference'):break
        assert len(attempts)<=16,'AMP fixture skip budget'
    reference=copy.deepcopy(model.state_dict())
    model.load_state_dict(replay_start['model'],strict=True);opt.load_state_dict(replay_start['optimizer']);scaler.load_state_dict(replay_start['scaler']);restore_rng(replay_start['rng'])
    assert step('explicit_synthetic_restore_replay')
    for k,v in model.state_dict().items():
        assert torch.equal(v,reference[k]), 'Restored update differs: '+k
    assert updates==3
    opt.zero_grad(set_to_none=True);model.eval()
    with torch.no_grad():
        real=torch.stack([ManifestDataset([r])[0][0] for r in train[:8]]).cuda()
        out,maps,_=four_maps(model,real,1)
        assert out.shape==(8,2) and maps['CAM'].shape==(8,1,7,7)
        assert torch.isfinite(out).all() and torch.isfinite(maps['CAM']).all()
    result={'status':'PASS','time':now(),'synthetic_actual_updates_discarded':updates,
            'synthetic_AMP_skips':sum(not a['updated'] for a in attempts),'synthetic_attempts':len(attempts),
            'explicit_synthetic_replay_updates':1,'real_preflight_optimizer_updates':0,'real_image_forward_images':8,
            'full_model_optimizer_scaler_RNG_restore_next_step':'bitwise tensor match PASS',
            'fixture_sha256':sha(fixture),'peak_allocated_bytes':torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
            'successful_step_seconds':[a['seconds'] for a in attempts if a['updated']],
            'formal_initialization':'fresh seed26; every preflight weight discarded',
            'state_keys':cpu['state_keys'],'optimizer_parameters':cpu['optimizer_parameters']}
    write_json(ROOT/'review/gpu_preflight.json',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    try:main()
    except BaseException as e:
        write_json(ROOT/'review/preflight_error.json',{'time':now(),'error':repr(e),'traceback':traceback.format_exc()})
        raise
