"""Local read-only inference. Test is four fixed Event images x all 105 models."""
from pathlib import Path
import argparse,collections,contextlib,csv,gc,json,os,shutil,subprocess,sys,time,traceback,xml.etree.ElementTree as ET
from prepare import ROOT,PROJECT,BASE,MIRROR,read,write,sha,utc,code_hashes
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(BASE))
import numpy as np
import torch
from PIL import Image
from common import state_digest
from encoder import Encoder
from model import Model,boxes,valid_grid
COUNTS=collections.Counter();OUT=None

def native_bf16():
    # torch 2.5's default includes slow BF16 software emulation on Turing.
    return torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported()

def compare_optimization_baseline(records,raw,old,oldraw):
    assert len(old)==len(records)==4
    changes=[]
    for a,b in zip(records,old):
        assert a['key']==b['key']
        np.testing.assert_allclose(a['classification_logit'],b['classification_logit'],atol=.001,rtol=.0003)
        assert a['predicted_label']==b['predicted_label'] and len(a['predictions'])==len(b['predictions'])
        if a['predictions']:
            aa,bb=a['predictions'][0],b['predictions'][0];assert aa['grid_index']==bb['grid_index']
            np.testing.assert_allclose(aa['xyxy'],bb['xyxy'],atol=.1,rtol=0)
        changes.append(abs(a['classification_logit']-b['classification_logit']))
    maximum={}
    for k in raw:
        np.testing.assert_allclose(raw[k],oldraw[k],atol=.001,rtol=.0003)
        maximum[k]=float(np.abs(raw[k]-oldraw[k]).max())
    return dict(status='PASS',baseline='same weights and four Event images, FP32 original Conv3D',maximum_logit_absolute_difference=max(changes),maximum_arrays_absolute_difference=maximum,
        fixed_tolerance=dict(logit_atol=.001,logit_rtol=.0003,map_atol=.001,map_rtol=.0003,box_px_atol=.1),same_classes_boxes_grid=True)

def emit(event,**kw):
    r=dict(event=event,utc=utc(),counts=dict(COUNTS),**kw)
    with (OUT/'journal.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
    write(OUT/'status.json',r)
    print(f"[{time.strftime('%H:%M:%S')}] {event} | models {COUNTS['models_completed']}/105 | head images {COUNTS['head_images_completed']} | "+str(kw),flush=True)

@contextlib.contextmanager
def lock():
    import msvcrt
    with (ROOT/'local_inference.lock').open('a+b') as f:
        f.seek(0)
        if not f.read(1):f.write(b'0');f.flush()
        f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1)
        try:yield
        finally:f.seek(0);msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)

def guard():
    assert torch.cuda.is_available(),'CUDA unavailable'
    assert shutil.disk_usage(ROOT).free>=3*1024**3,'Need 3 GiB free on output volume'
    text=subprocess.check_output(['nvidia-smi','-q','-x'],text=True,encoding='utf-8',errors='replace')
    tree=ET.fromstring(text);processes=[];blocked=[]
    for p in tree.findall('.//process_info'):
        d={x.tag:x.text for x in p};processes.append(d)
        name=(d.get('process_name') or '').lower();typ=d.get('type','');pid=int(d.get('pid','0'))
        # Desktop C+G entries (Chrome, remote desktop etc.) are not evidence of training.
        if pid!=os.getpid() and (typ=='C' or (typ=='C+G' and any(x in name for x in ['python','train_worker','torchrun']))):blocked.append(d)
    assert not blocked,'Concurrent compute process detected: '+json.dumps(blocked)
    free,total=torch.cuda.mem_get_info();assert free>=2300*1024**2,f'GPU free memory {free/1024**2:.0f} MiB; need 2300 MiB. No process killed.'
    return dict(gpu=torch.cuda.get_device_name(),free_mib=free/1024**2,total_mib=total/1024**2,processes=processes,
        native_bf16=native_bf16(),device_capability=list(torch.cuda.get_device_capability()),torch_bf16_including_emulation=torch.cuda.is_bf16_supported(),python=sys.executable,torch=torch.__version__)

@torch.inference_mode()
def encode(enc,rows,kind,storage_round=False):
    bank=[]
    for i,r in enumerate(rows):
        COUNTS[kind+'_encoder_images_started']+=1
        with Image.open(r['snapshot']) as im:im=im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC)
        if kind=='historical':f=enc.encode([im]).half().float()
        else:
            inp=enc.processor(images=[im],do_resize=False,return_tensors='pt');grid=inp['image_grid_thw']
            assert grid.tolist()==[[1,28,28]]
            ctx=torch.autocast('cuda',dtype=torch.bfloat16) if native_bf16() else contextlib.nullcontext()
            with ctx:o=enc.vision(inp['pixel_values'].cuda(),grid.cuda())
            tokens=o[0] if isinstance(o,tuple) else o.pooler_output
            assert tokens.shape==(196,2560)
            f=tokens.reshape(1,14,14,2560).permute(0,3,1,2).float()
        assert torch.isfinite(f).all(),'Nonfinite encoder output'
        if storage_round:f=f.half().float()
        bank.append(f.cpu());COUNTS[kind+'_encoder_images_completed']+=1
        if (i+1)%25==0:emit('encoding',encoder=kind,completed=i+1,total=len(rows))
    return torch.cat(bank)

def decode(o,c,rows):
    bb=boxes(o['boxes'],c).reshape(len(rows),196,4).clamp(0,1)
    sc=o['objectness'].sigmoid()[:,0].flatten(1).masked_fill(~valid_grid(bb.device)[None],-1)
    assert all(torch.isfinite(o[k]).all() for k in ('objectness','boxes','P','class_score'))
    records=[]
    for r,b,s,logit in zip(rows,bb,sc,o['class_score']):
        pred=[]
        for ix in torch.argsort(s,descending=True,stable=True).tolist():
            if float(s[ix])<.3:break
            q=b[ix]
            if bool((q[2]>q[0])&(q[3]>q[1])):
                scale=q.new_tensor([r['width'],r['height'],r['width'],r['height']])
                pred=[dict(xyxy=(q*scale).tolist(),normalized_xyxy=q.tolist(),score=float(s[ix]),grid_index=ix)];break
        z=float(logit);prob=float(torch.sigmoid(logit))
        records.append(dict(key=r['key'],image_sha256=r['sha256'],width=r['width'],height=r['height'],label=None,
            predictions=pred,classification_logit=z,positive_probability=prob,predicted_label=int(z>=0)))
    return records,dict(objectness=o['objectness'][:,0].sigmoid().cpu().numpy(),P=o['P'].cpu().numpy(),boxes_normalized_xyxy=bb.cpu().numpy())

@torch.inference_mode()
def predict(net,features,c,rows):
    records=[];arrays=[]
    for start in range(0,len(rows),8):
        rr=rows[start:start+8];COUNTS['head_images_started']+=len(rr)
        o=net(features[start:start+len(rr)].cuda().float());p,a=decode(o,c,rr)
        records.extend(p);arrays.append(a);COUNTS['head_images_completed']+=len(rr)
    return records,{k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]}

def allowed(vision,ident):
    return {n for n,p in vision.named_parameters() if (ident!='U0' and n.startswith('merger.')) or
        (ident=='U6' and not n.startswith('deepstack_merger_list.')) or
        (ident=='U3' and n.startswith('blocks.') and int(n.split('.')[1])>=20)}

def parity_reference(enc,net,c,m):
    """Two fixed saved reference images; report differences, never tune to them."""
    folder=Path(m['weight']).parent;ref=read(folder/'final/predictions.json')[:2]
    manifest=read(MIRROR/'aurora_ablation_20261104/aurora_b_cloud/data/manifest.json')
    lookup={r['domain']+'_'+r['id']:r for r in manifest};rr=[]
    for r in ref:
        v=lookup[r['key']];p=MIRROR/'aurora_ablation_20261104/aurora_b_cloud'/v['image']
        assert p.is_file(),str(p)
        with Image.open(p) as im:w,h=im.size
        rr.append(dict(key=r['key'],snapshot=str(p),sha256=sha(p),width=w,height=h))
    f=encode(enc,rr,'reference');actual,_=predict(net,f,c,rr)
    changes=[]
    for a,b in zip(actual,ref):
        pa,pb=a['predictions'],b['predictions'];same=len(pa)==len(pb)
        changes.append(dict(key=a['key'],local_logit=a['classification_logit'],cloud_logit=b['classification_logit'],
            abs_logit_difference=abs(a['classification_logit']-b['classification_logit']),classification_agrees=(a['classification_logit']>=0)==(b['classification_logit']>=0),
            box_presence_agrees=same,grid_agrees=same and (not pa or pa[0]['grid_index']==pb[0]['grid_index']),
            local_box=pa,cloud_box=pb,max_absolute_box_difference_px=max(abs(x-y) for x,y in zip(pa[0]['xyxy'],pb[0]['xyxy'])) if pa and pb else None))
    return dict(status='MEASURED_NOT_TUNED',note='FP32 local vs BF16 cloud; differences retained',records=changes)

def run(test):
    global OUT
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    frozen=read(ROOT/'manifest.json');assert sha(ROOT/'manifest.json')==read(ROOT/'preparation_receipt.json')['manifest_sha256']
    patch=read(ROOT/'patch_optimization_acceptance.json');assert patch['status']=='PASS' and patch['patch_code_sha256']==sha(ROOT/'fast_patch.py')
    code=code_hashes()
    if not test:
        accepted=read(ROOT/'test_acceptance.json');assert accepted['status']=='PASS' and accepted['code_sha256']==code,'Run -Test again after code changes.'
        assert accepted['manifest_sha256']==sha(ROOT/'manifest.json')
    stamp=time.strftime('%Y%m%d_%H%M%S')+'_'+str(os.getpid());OUT=ROOT/('tests' if test else 'runs')/stamp;OUT.mkdir(parents=True,exist_ok=False)
    with lock():
        env=guard();write(OUT/'environment.json',env)
        for p,h in frozen['bindings'].items():assert sha(p)==h,'Frozen source changed: '+p
        for m in frozen['models']:assert sha(m['weight'])==m['weight_sha256'],'Weight changed: '+m['job']
        chosen=frozen['images'][:4] if test else frozen['images'];rows=[]
        (OUT/'images').mkdir()
        for r in chosen:
            assert sha(r['path'])==r['sha256'],'Event input changed: '+r['filename']
            target=OUT/'images'/(r['key']+Path(r['path']).suffix.lower());shutil.copyfile(r['path'],target)
            assert sha(target)==r['sha256'];rows.append(dict(**r,snapshot=str(target)))
        write(OUT/'input_manifest.json',rows);write(OUT/'launch_receipt.json',dict(pid=os.getpid(),utc=utc(),test=test,images=len(rows),models=105,policy=frozen['policy'],code_sha256=code,manifest_sha256=sha(ROOT/'manifest.json'),new_optimizer_updates=0))
        write(OUT/'runtime_patch_optimization.json',patch)
        emit('run_start',mode='TEST_4_IMAGES' if test else 'FULL_EVENT',device=env['gpu'])
        enc=Encoder(torch.device('cuda:0'));features=encode(enc,rows,'historical');np.save(OUT/'shared_historical_features.npy',features.numpy().astype(np.float16))
        del enc;gc.collect();torch.cuda.empty_cache()
        u0bank=None;u0base=None;models=[]
        for m in frozen['models']:
            emit('model_start',job=m['job'])
            cp=torch.load(m['weight'],map_location='cpu',weights_only=False);isnew=m['family']=='core9';c=cp['config']['task'] if isnew else cp['config']
            assert c['threshold']==.3
            net=Model(c,m['seed']);net.load_state_dict(cp['task' if isnew else 'model'],strict=True);net.cuda().eval().requires_grad_(False)
            before=state_digest(net);reference=None;encoder_versions=None;original_features=None;old_predictions=None;old_raw=None
            if isnew:
                enc=Encoder(torch.device('cuda:0'));enc.vision.float();params=dict(enc.vision.named_parameters())
                assert set(cp['encoder_delta'])==set(cp['encoder_parameter_names'])==allowed(enc.vision,m['id'])
                with torch.no_grad():
                    for name,t in cp['encoder_delta'].items():params[name].copy_(t.to(device='cuda',dtype=torch.float32))
                enc.vision.eval().requires_grad_(False);encoder_versions={n:p._version for n,p in params.items()}
                if not env['native_bf16']:
                    if test:
                        if m['id']=='U0' and u0base is not None:original_features=u0base
                        else:
                            original_features=encode(enc,rows,'patch_baseline')
                            if m['id']=='U0':u0base=original_features
                    from fast_patch import install
                    install(enc.vision)
                if test:reference=parity_reference(enc,net,c,m)
                if m['id']=='U0' and u0bank is not None:own=u0bank;COUNTS['u0_feature_reuse_images']+=len(rows)
                else:
                    own=encode(enc,rows,'core')
                    if m['id']=='U0':u0bank=own
                f=own
            else:f=features
            del cp
            records,raw=predict(net,f,c,rows)
            optimization_parity=None
            if original_features is not None:
                torch.testing.assert_close(f,original_features,atol=.001,rtol=.0003)
                old_predictions,old_raw=predict(net,original_features,c,rows)
                optimization_parity=compare_optimization_baseline(records,raw,old_predictions,old_raw)
            assert state_digest(net)==before
            if isnew:assert encoder_versions=={n:p._version for n,p in params.items()}
            assert sha(m['weight'])==m['weight_sha256']
            folder=OUT/'results'/m['job'];folder.mkdir(parents=True,exist_ok=False)
            write(folder/'predictions.json',records);np.savez_compressed(folder/'raw_maps.npz',**raw)
            if old_predictions is not None:
                write(folder/'fp32_original_predictions.json',old_predictions);np.savez_compressed(folder/'fp32_original_raw_maps.npz',**old_raw)
            write(folder/'inference_receipt.json',dict(status='PASS',job=m['job'],images=len(rows),new_optimizer_updates=0,
                weight_sha256_before_after=m['weight_sha256'],head_state_sha256_before_after=before,precision='BF16' if isnew and env['native_bf16'] else 'FP32' if isnew else 'official FP16 -> FP16 cache -> FP32 head',
                reference_comparison=reference,optimization_vs_local_baseline=optimization_parity,predictions_sha256=sha(folder/'predictions.json'),raw_maps_sha256=sha(folder/'raw_maps.npz')))
            models.append({k:v for k,v in m.items() if k!='weight'});COUNTS['models_completed']+=1
            emit('model_completed',job=m['job'],empty=sum(not r['predictions'] for r in records))
            del net,raw,records,f
            if isnew:del enc,params,own,original_features,old_predictions,old_raw
            gc.collect();torch.cuda.empty_cache()
        assert COUNTS['models_completed']==105
        assert COUNTS['head_images_started']==COUNTS['head_images_completed']==105*len(rows)+(18 if test else 0)+(36 if test and not env['native_bf16'] else 0)
        for k in ['historical','core','reference','patch_baseline']:assert COUNTS[k+'_encoder_images_started']==COUNTS[k+'_encoder_images_completed']
        assert COUNTS['historical_encoder_images_completed']==len(rows) and COUNTS['core_encoder_images_completed']==7*len(rows)
        assert COUNTS['reference_encoder_images_completed']==(18 if test else 0)
        assert COUNTS['patch_baseline_encoder_images_completed']==(28 if test and not env['native_bf16'] else 0)
        for p,h in frozen['bindings'].items():assert sha(p)==h
        write(OUT/'models.json',models)
        from review_server import build
        build(OUT,rows,models,test)
        result=dict(status='PASS',utc=utc(),test=test,images=len(rows),models=105,prediction_rows=105*len(rows),counts=dict(COUNTS),new_optimizer_updates=0,
            code_sha256=code,manifest_sha256=sha(ROOT/'manifest.json'),source_weights_unchanged=True,review=str(OUT/'index.html'))
        write(OUT/'completion_receipt.json',result);write(OUT/'worker_exit.json',dict(exit_code=0,utc=utc()))
        if test:write(ROOT/'test_acceptance.json',dict(**result,run=str(OUT)))
        else:write(ROOT/'latest_full_run.json',dict(run=str(OUT)))
        emit('completed',review=str(OUT/'index.html'))
        print('RESULT: '+str(OUT),flush=True)
        return OUT

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--test',action='store_true');a=ap.parse_args()
    try:run(a.test)
    except BaseException:
        if OUT is not None:
            write(OUT/'failure.json',dict(status='FAILED_NO_AUTOMATIC_RETRY',utc=utc(),counts=dict(COUNTS),traceback=traceback.format_exc()))
            write(OUT/'worker_exit.json',dict(exit_code=1,utc=utc()))
        raise
if __name__=='__main__':main()
