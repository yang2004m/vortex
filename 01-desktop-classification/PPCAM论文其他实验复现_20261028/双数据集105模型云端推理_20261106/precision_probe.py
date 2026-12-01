"""Fixed sixteen saved-reference images. Diagnose arithmetic only; no optimization."""
import cloud_infer as c
from PIL import Image
import torch,json
from pathlib import Path

def main():
    out=c.ROOT/'precision_probe_receipt.json'
    assert not out.exists()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    m=next(m for m in c.read(c.ROOT/'model_manifest.json') if m['job']=='U0_seed26')
    cp=torch.load(m['weight'],map_location='cpu',weights_only=False)
    net=c.Model(cp['config']['task'],26).cuda().eval().requires_grad_(False)
    net.load_state_dict(cp['task'])
    enc=c.Encoder(torch.device('cuda:0'));enc.vision.float()
    refs=c.read(Path(m['weight']).parent/'final/predictions.json')[:16]
    sources={r['domain']+'_'+r['id']:r for r in c.read(c.PKG/'data/manifest.json')}
    ims=[];rows=[]
    for ref in refs:
        r=sources[ref['key']]
        with Image.open(c.PKG/r['image']) as im:
            w,h=im.size;ims.append(im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC))
        rows.append(dict(key=ref['key'],dataset='reference',image_sha256=r['image_sha256'],width=w,height=h))
    records=[]
    # Deterministic flag is the only changed execution option in this probe.
    for deterministic in [False,True]:
        torch.backends.cudnn.deterministic=deterministic
        actual=[]
        for i in range(0,16,2):
            f=c.encode_core(enc,ims[i:i+2],'probe')
            p,_=c.head(net,f,cp['config']['task'],rows[i:i+2],'probe');actual+=p
        try:check=c.parity(actual,refs,c.read(c.ROOT/'frozen_policy.json'))
        except AssertionError as e:check=dict(status='FAIL',error=str(e))
        records.append(dict(cudnn_deterministic=deterministic,check=check,actual=actual))
    c.write(out,dict(records=records,counts=dict(c.COUNTS),new_optimizer_updates=0,weight_sha256=c.sha(m['weight'])))
    print(json.dumps([dict(deterministic=x['cudnn_deterministic'],check=x['check']) for x in records]))
if __name__=='__main__':main()
