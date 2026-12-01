"""One fixed image, two read-only FP32 encoder passes to verify patch rewrite."""
import gc,time
import torch
from PIL import Image
from infer import guard,lock,Encoder
from prepare import ROOT,read,write,sha,utc
from fast_patch import install,cpu_contract

def main():
    assert read(ROOT/'test_acceptance.json')['status']=='PASS','Complete baseline four-image test first.'
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    out=ROOT/'patch_check'/time.strftime('%Y%m%d_%H%M%S');out.mkdir(parents=True,exist_ok=False)
    with lock():
        env=guard();enc=Encoder(torch.device('cuda:0'));enc.vision.float()
        r=read(ROOT/'manifest.json')['images'][0];assert sha(r['path'])==r['sha256']
        with Image.open(r['path']) as im:im=im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC)
        p=enc.processor(images=[im],do_resize=False,return_tensors='pt');x=p['pixel_values'].cuda();g=p['image_grid_thw'].cuda()
        vers={n:p._version for n,p in enc.vision.named_parameters()}
        counts=dict(encoder_images_started=0,encoder_images_completed=0,optimizer_updates=0)
        def forward():
            counts['encoder_images_started']+=1;torch.cuda.synchronize();t=time.perf_counter()
            with torch.inference_mode():o=enc.vision(x,g)
            a=o[0] if isinstance(o,tuple) else o.pooler_output;torch.cuda.synchronize();elapsed=time.perf_counter()-t
            assert torch.isfinite(a).all();a=a.float().cpu();counts['encoder_images_completed']+=1
            return a,elapsed
        a,t0=forward();install(enc.vision);b,t1=forward();torch.testing.assert_close(a,b,atol=1e-3,rtol=3e-4)
        assert vers=={n:p._version for n,p in enc.vision.named_parameters()}
        result=dict(status='PASS',utc=utc(),counts=counts,environment=env,cpu=cpu_contract(),image_sha256=r['sha256'],
            original_seconds=t0,linear_patch_seconds=t1,maximum_feature_absolute_difference=float((a-b).abs().max()),
            tolerance=dict(atol=.001,rtol=.0003),patch_code_sha256=sha(ROOT/'fast_patch.py'),baseline_test=read(ROOT/'test_acceptance.json')['run'])
        write(out/'receipt.json',result);write(ROOT/'patch_optimization_acceptance.json',dict(**result,run=str(out)));print(result,flush=True)
if __name__=='__main__':main()
