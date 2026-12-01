"""CPU-only reduced integration fixture, never a formal experiment or initialization."""
from pathlib import Path
from datetime import datetime
import ast,copy,json,os
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np
import torch
from PIL import Image
from common import ROOT,read,write,sha,binding,utc

def main():
    import worker
    from stable_api import model,native_maps,dataset
    from infer import ppcam_box,qwen_box,panel_files
    for p in ROOT.rglob('*.py'):ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    torch.set_num_threads(2)
    fixture=ROOT/'checks'/('flow_fixture_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    fixture.mkdir();write(fixture/'source_binding.json',binding())
    original_read=worker.read;c=read(ROOT/'config.json')
    tiny={**c,'source_epochs':1,'real_epochs':1,'ppcam_batch':2,'source_batch':4,'real_batch':2,'replay_batch':2}
    def subset(rows):
        train=[next(r for r in rows if r['split']=='train' and r['label']==label) for label in [0,1]]
        val=[next(r for r in rows if r['split']=='validation' and r['label']==label) for label in [0,1]]
        # Four image exposures with explicit duplicate rows in a fixture, not an altered formal split.
        return train+copy.deepcopy(train)+val
    source=subset(read(ROOT/'data/synthetic.json'));real=subset(read(ROOT/'data/real.json'))
    def fixture_read(p):
        p=Path(p)
        if p==ROOT/'config.json':return tiny
        if p==ROOT/'data/synthetic.json':return source
        if p==ROOT/'data/real.json':return real
        return original_read(p)
    worker.read=fixture_read
    try:
        for arm in c['arms']:worker.train(fixture,arm,torch.device('cpu'))
    finally:worker.read=original_read
    receipts={arm:read(fixture/arm/'training_receipt.json') for arm in c['arms']}
    assert len({r['real_order_sha256'] for r in receipts.values()})==1
    assert receipts[c['arms'][0]]['initial_state_sha256']==receipts[c['arms'][2]]['initial_state_sha256']
    # Check model save/reload and both coordinate decoders, including empty output behavior.
    cp=torch.load(fixture/c['arms'][0]/'real_final.pt',map_location='cpu',weights_only=False)
    m=model().eval();m.load_state_dict(cp['model'],strict=True);ds=dataset(real[:2],False)
    with torch.no_grad():z,heat=native_maps(m,ds[0][0][None])
    row=read(ROOT/'data/targets.json')[0]
    with Image.open(row['image']) as im:image=im.convert('RGB')
    w,h=image.size;pred,hm,_=ppcam_box(heat[0].numpy(),w,h,.2)
    panel_files(fixture,row,image,hm,pred)
    assert ppcam_box(np.zeros((20,20),np.float32),w,h,.2)[0]==[]
    boxes=np.zeros((14,14,4),np.float32);boxes[:]=[.25,.3,.75,.8]
    scores=np.zeros((14,14),np.float32);scores[7,7]=.9
    q=qwen_box(scores,boxes,w,h,.3);np.testing.assert_allclose(q[0]['xyxy'],[w*.25,h*.3,w*.75,h*.8])
    assert qwen_box(scores*0,boxes,w,h,.3)==[]
    saved={str(p.relative_to(fixture)):sha(p) for p in fixture.rglob('*.pt')}
    # Delete only our temporary fixture weights after hashing, preserving receipts/logs/previews.
    for p in fixture.rglob('*.pt'):p.unlink()
    write(fixture/'fixture_receipt.json',{'status':'PASS','utc':utc(),'fixture_only':True,'formal_updates':0,
        'discarded_cpu_updates':sum(r['counts']['optimization_updates'] for r in receipts.values()),
        'new_gpu_forwards':0,'new_official_encoder_forwards':0,'temporary_checkpoint_sha256':saved,
        'training_receipts':receipts,'temporary_weights_deleted_after_reload_verification':True})
    write(ROOT/'checks/flow_test_latest.json',{'path':str(fixture),'status':'PASS','utc':utc()})
    print('THREE-METHOD CPU FLOW PASS '+str(fixture),flush=True)

if __name__=='__main__':main()
