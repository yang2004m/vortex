"""All105 fixed finals on Event + YellowRiver. No optimizer or training targets."""
from pathlib import Path
import os,sys,json,hashlib,datetime,collections,contextlib,gc,types,time,traceback,zipfile,tarfile,shutil
if os.name=='posix':import fcntl
ROOT=Path(__file__).resolve().parent
PKG=Path(os.environ.get('AURORA_BASE','/root/autodl-tmp/aurora_ablation_20261104/aurora_b_cloud'))
sys.path.insert(0,str(PKG))
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from common import canonical,state_digest
from model import Model,boxes,valid_grid
from encoder import Encoder
from runtime import idle_gpu
COUNTS=collections.Counter();OUT=None

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(t,p)
def emit(event,**kw):
    r=dict(event=event,utc=utc(),counts=dict(COUNTS),**kw)
    with (OUT/'journal.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
    write(OUT/'status.json',r);print(json.dumps(r,ensure_ascii=False),flush=True)
def bound_code():
    return {name:sha(ROOT/name) for name in ['cloud_infer.py','run_suite.py','test_decode.py']}

def batch_attention(self,hidden_states,cu_seqlens,rotary_pos_emb=None,position_embeddings=None,**kwargs):
    from transformers.models.qwen3_vl.modeling_qwen3_vl import apply_rotary_pos_emb_vision
    n=784;seq=hidden_states.shape[0];assert seq%n==0;batch=seq//n
    assert cu_seqlens.tolist()==list(range(0,(batch+1)*n,n))
    q,k,v=self.qkv(hidden_states).reshape(seq,3,self.num_heads,-1).permute(1,0,2,3).unbind(0)
    cos,sin=position_embeddings;q,k=apply_rotary_pos_emb_vision(q,k,cos,sin)
    def group(t):return t.reshape(batch,n,self.num_heads,-1).transpose(1,2)
    a=F.scaled_dot_product_attention(group(q),group(k),group(v),dropout_p=0.,is_causal=False,scale=self.scaling)
    return self.proj(a.transpose(1,2).reshape(seq,-1).contiguous())

def allowed(vision,ident):
    return {n for n,p in vision.named_parameters() if (ident!='U0' and n.startswith('merger.')) or (ident=='U6' and not n.startswith('deepstack_merger_list.')) or (ident=='U3' and n.startswith('blocks.') and int(n.split('.')[1])>=20)}

@torch.inference_mode()
def encode_core(enc,images,kind):
    COUNTS[kind+'_encoder_images_started']+=len(images)
    # Call the sealed training implementation itself, including its patch/position
    # order and BF16 scope. Temporary IDs never refer to training records.
    ids=[-10000-i for i in range(len(images))]
    enc.image_cache.update(dict(zip(ids,images)));enc.pixels.clear()
    if hasattr(enc,'cache'):enc.cache.clear()
    f=enc.encode(ids,False)
    assert f.shape==(len(images),2560,14,14) and torch.isfinite(f).all()
    assert torch.equal(f,f.bfloat16().float()),'Original BF16 output must widen losslessly'
    f=f.bfloat16()
    enc.image_cache.clear();enc.pixels.clear()
    if hasattr(enc,'cache'):enc.cache.clear()
    COUNTS[kind+'_encoder_images_completed']+=len(images);return f

def decode(o,c,rows):
    bb=boxes(o['boxes'],c).reshape(len(rows),196,4).clamp(0,1).cpu().numpy()
    obj=o['objectness'][:,0].sigmoid().cpu().numpy();pat=o['P'].cpu().numpy();logits=o['class_score'].cpu().numpy()
    assert all(np.isfinite(x).all() for x in [bb,obj,pat,logits])
    v=valid_grid(torch.device('cpu')).numpy();scores=obj.reshape(len(rows),196)
    keep=v[None]&(bb[:,:,2]>bb[:,:,0])&(bb[:,:,3]>bb[:,:,1]);rank=np.where(keep,scores,-1)
    # argmax returns the first index on ties: identical to stable descending first-valid.
    best=rank.argmax(1);records=[]
    for i,(r,z,k) in enumerate(zip(rows,logits,best)):
        pred=[];score=float(rank[i,k])
        if score>=.3:
            q=bb[i,k];native=q*np.array([r['width'],r['height'],r['width'],r['height']],dtype=np.float64)
            pred=[dict(xyxy=native.tolist(),normalized_xyxy=q.tolist(),score=score,grid_index=int(k))]
        z=float(z);prob=float(1/(1+np.exp(-z))) if z>=0 else float(np.exp(z)/(1+np.exp(z)))
        records.append(dict(key=r['key'],dataset=r['dataset'],image_sha256=r['image_sha256'],width=r['width'],height=r['height'],label=None,
            predictions=pred,classification_logit=z,positive_probability=prob,predicted_label=int(z>=0)))
    return records,dict(objectness=obj,P=pat,boxes_normalized_xyxy=bb)

@torch.inference_mode()
def head(net,f,c,rows,kind):
    COUNTS[kind+'_head_images_started']+=len(rows)
    o=net(f.cuda().float());r,a=decode(o,c,rows);COUNTS[kind+'_head_images_completed']+=len(rows);return r,a

def parity(actual,reference,policy):
    assert len(actual)==len(reference)==16;t=policy['parity_tolerance'];diffs=[]
    np.testing.assert_allclose([r['classification_logit'] for r in actual],[r['classification_logit'] for r in reference],atol=t['logit_atol'],rtol=t['logit_rtol'])
    for a,b in zip(actual,reference):
        assert (a['classification_logit']>=0)==(b['classification_logit']>=0),'Reference class change'
        assert len(a['predictions'])==len(b['predictions']),'Reference box presence change'
        if a['predictions']:
            p,q=a['predictions'][0],b['predictions'][0];assert p['grid_index']==q['grid_index'],'Reference candidate change'
            np.testing.assert_allclose(p['xyxy'],q['xyxy'],atol=t['box_px_atol'],rtol=0)
            assert abs(p['score']-q['score'])<=t['score_atol']
        diffs.append(abs(a['classification_logit']-b['classification_logit']))
    return dict(status='PASS',images=16,max_logit_absolute_difference=max(diffs),tolerance=t,same_class_box_presence_grid=True)

def saved_reference(net,enc,c,m,policy,keymap,oldbank):
    reference=read(Path(m['weight']).parent/'final/predictions.json')[:16]
    rr=[]
    for r in reference:
        source=keymap[r['key']];p=PKG/source['image']
        with Image.open(p) as im:w,h=im.size
        rr.append(dict(key=r['key'],dataset='reference',image_sha256=source['image_sha256'],width=w,height=h))
    if m['family']=='historical96':
        f=torch.from_numpy(np.stack([oldbank[keymap[r['key']]['index']] for r in reference])).cuda().float()
        actual,_=head(net,f,c,rr,'parity');del f
    else:
        actual=[];native=[]
        import train_worker as sealed_worker
        for start in range(0,16,2):
            ims=[]
            for r in reference[start:start+2]:
                with Image.open(PKG/keymap[r['key']]['image']) as im:ims.append(im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC))
            f=encode_core(enc,ims,'parity');p,_=head(net,f,c,rr[start:start+2],'parity');actual.extend(p)
            # Independent native GPU stable-sort decoder, same frozen BF16 bank.
            with torch.inference_mode():
                COUNTS['native_reference_head_images_started']+=len(ims)
                o=net(f.cuda().float());pp,_=sealed_worker.decode(o,c,torch.device('cuda:0'))
                COUNTS['native_reference_head_images_completed']+=len(ims)
            for j,(row,pred) in enumerate(zip(rr[start:start+2],pp)):
                pred=[{**q,'xyxy':(np.asarray(q['xyxy'])/440*np.array([row['width'],row['height'],row['width'],row['height']])).tolist()} for q in pred]
                native.append(dict(classification_logit=float(o['class_score'][j]),predictions=pred))
        check=parity(actual,native,policy)
        # Cross-machine historical BF16 differences are disclosed, never hidden by
        # increasing tolerance or treating saved results as newly reproduced.
        try:saved=parity(actual,reference,policy)
        except AssertionError as e:
            saved=dict(status='HISTORICAL_NUMERIC_MISMATCH',error=str(e),max_logit_absolute_difference=max(abs(a['classification_logit']-b['classification_logit']) for a,b in zip(actual,reference)))
        return dict(**check,reference='sealed Online/FastOnline and native stable-sort decoder on current GPU',historical_saved_comparison=saved)
    return parity(actual,reference,policy)

def save_npz(path,arrays):
    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for k,a in arrays.items():
            with z.open(k+'.npy','w',force_zip64=True) as f:np.lib.format.write_array(f,np.asarray(a),allow_pickle=False)

def main(smoke):
    global OUT
    assert os.name=='posix','This cloud entry is Linux-only; local Event inference has a separate tested entry'
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported(),'Native BF16 GPU required; no silent precision substitution'
    OUT=ROOT/('smoke_v2' if smoke else 'run');assert not OUT.exists(),'Output already exists; no replay or overwrite';OUT.mkdir()
    gpu=(Path('/tmp')/('aurora_b_'+canonical(os.environ.get('CUDA_VISIBLE_DEVICES','0'))[:12]+'.lock')).open('a+')
    fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB);idle_gpu()
    own=(ROOT/'inference.lock').open('a+');fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert shutil.disk_usage(ROOT).free>=12*1024**3,'Need 12GiB free for both datasets and results'
    models=read(ROOT/'model_manifest.json');allrows=read(ROOT/'input_manifest.json');policy=read(ROOT/'frozen_policy.json');bundle=read(ROOT/'input_bundle_receipt.json')
    assert sha(ROOT/'input_manifest.json')==bundle['manifest_sha256'] and sha(ROOT/'model_manifest.json')==bundle['model_manifest_sha256'] and sha(ROOT/'frozen_policy.json')==bundle['policy_sha256']
    bindings=read(ROOT/'source_bindings.json')
    for p,h in bindings.items():assert sha(p)==h,'Frozen source/encoder mismatch '+p
    for m in models:assert sha(m['weight'])==m['weight_sha256'],'Fixed final checkpoint mismatch '+m['job']
    if not smoke:
        acc=read(ROOT/'smoke_v2/completion_receipt.json');assert acc['status']=='PASS' and acc['code_sha256']==bound_code() and read(ROOT/'smoke_v2/worker_exit.json')['exit_code']==0
    rows=[r for name in ['Event','YellowRiver'] for r in [r for r in allrows if r['dataset']==name][:4]] if smoke else allrows
    assert len(models)==105 and len(rows)==(8 if smoke else 9634)
    images=[]
    for i,r in enumerate(rows):
        p=ROOT/r['image'];assert sha(p)==r['image_sha256']
        with Image.open(p) as im:images.append(im.convert('RGB').resize((448,448),Image.Resampling.BICUBIC))
    write(OUT/'input_manifest.json',rows);write(OUT/'launch_receipt.json',dict(pid=os.getpid(),utc=utc(),smoke=smoke,images=len(rows),models=105,code_sha256=bound_code(),gpu=torch.cuda.get_device_name(),capability=torch.cuda.get_device_capability(),new_optimizer_updates=0))
    emit('run_start',smoke=smoke,images=len(rows),models=105)
    n=len(rows);enc=Encoder(torch.device('cuda:0'));features=torch.empty((n,2560,14,14),dtype=torch.float16,device='cpu')
    for start in range(0,n,4):
        ims=images[start:start+4];COUNTS['formal_encoder_images_started']+=len(ims)
        f=enc.encode(ims).half();features[start:start+len(ims)].copy_(f.cpu());COUNTS['formal_encoder_images_completed']+=len(ims)
        if start%256==0:emit('shared_encoding',completed=min(start+4,n),total=n)
    del enc,f;gc.collect();torch.cuda.empty_cache();emit('shared_encoding_completed')
    source_rows=read(PKG/'data/manifest.json');keymap={r['domain']+'_'+r['id']:r for r in source_rows};oldbank=np.load(PKG/'data/features.npy',mmap_mode='r',allow_pickle=False) if smoke else None
    ordered=[m for m in models if m['family']=='historical96']+[m for m in models if m['id']=='U0']+[m for m in models if m['family']=='core9' and m['id']!='U0']
    u0=None
    for mi,m in enumerate(ordered):
        emit('model_start',job=m['job']);cp=torch.load(m['weight'],map_location='cpu',weights_only=False);new=m['family']=='core9';c=cp['config']['task'] if new else cp['config'];assert c['threshold']==.3
        net=Model(c,m['seed']);net.load_state_dict(cp['task' if new else 'model'],strict=True);net.cuda().eval().requires_grad_(False);before=state_digest(net);enc=None;versions=None
        if new:
            if features is not None:del features;features=None;gc.collect()
            os.environ['AURORA_BASE']=str(PKG);os.environ['AURORA_ORIGINAL']='/root/autodl-tmp/qwen_unfreeze_20261105'
            sys.path.insert(0,os.environ['AURORA_ORIGINAL']);sys.path.insert(0,'/root/autodl-tmp/qwen_unfreeze_fast_v2_20261105')
            from online import Online
            from fast_online import FastOnline
            execution=dict(cp['config'],gradient_checkpointing=False,cache_device='cpu')
            enc=(Online if m['job']=='U0_seed26' else FastOnline)(execution)
            params=dict(enc.vision.named_parameters());assert set(cp['encoder_delta'])==set(cp['encoder_parameter_names'])==allowed(enc.vision,m['id'])
            with torch.no_grad():
                for name,t in cp['encoder_delta'].items():params[name].copy_(t.cuda())
            enc.vision.eval().requires_grad_(False)
            versions={k:p._version for k,p in params.items()}
        del cp
        check=saved_reference(net,enc,c,m,policy,keymap,oldbank) if smoke else dict(status='REUSED_SIGNED_SMOKE_PASS',receipt_sha256=sha(ROOT/'smoke_v2/results'/m['job']/'inference_receipt.json'))
        records=[];arrays=[]
        for start in range(0,n,16):
            rr=rows[start:start+16]
            if not new:f=features[start:start+len(rr)]
            else:
                parts=[encode_core(enc,images[j:min(j+2,start+len(rr))],'formal') for j in range(start,start+len(rr),2)];f=torch.cat(parts);del parts
            p,a=head(net,f,c,rr,'formal');records.extend(p);arrays.append(a);del f
            if start and start%1024==0:emit('model_progress',job=m['job'],completed=min(start+16,n),total=n)
        raw={k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]};del arrays
        assert state_digest(net)==before and sha(m['weight'])==m['weight_sha256']
        if new:assert versions=={k:p._version for k,p in params.items()}
        folder=OUT/'results'/m['job'];folder.mkdir(parents=True,exist_ok=False)
        write(folder/'predictions.json',records);save_npz(folder/'raw_maps.npz',raw)
        summary={name:dict(images=sum(r['dataset']==name for r in records),boxes=sum(r['dataset']==name and bool(r['predictions']) for r in records),predicted_positive=sum(r['dataset']==name and r['predicted_label']==1 for r in records)) for name in ['Event','YellowRiver']}
        write(folder/'inference_receipt.json',dict(status='PASS',job=m['job'],images=n,summary=summary,classifier_trained=m['classifier_trained'],new_optimizer_updates=0,
            weight_sha256_before_after=m['weight_sha256'],task_state_sha256_before_after=before,parity=check,predictions_sha256=sha(folder/'predictions.json'),raw_maps_sha256=sha(folder/'raw_maps.npz')))
        COUNTS['models_completed']+=1;emit('model_completed',job=m['job'],summary=summary)
        del net,records,raw
        if new:del enc,params
        gc.collect();torch.cuda.empty_cache()
    assert COUNTS['models_completed']==105
    assert COUNTS['formal_head_images_started']==COUNTS['formal_head_images_completed']==n*105
    assert COUNTS['formal_encoder_images_started']==COUNTS['formal_encoder_images_completed']==n*10
    assert COUNTS['parity_head_images_started']==COUNTS['parity_head_images_completed']==(1680 if smoke else 0)
    assert COUNTS['parity_encoder_images_started']==COUNTS['parity_encoder_images_completed']==(144 if smoke else 0)
    assert COUNTS['native_reference_head_images_started']==COUNTS['native_reference_head_images_completed']==(144 if smoke else 0)
    for p,h in bindings.items():assert sha(p)==h
    files={str(p.relative_to(OUT)):sha(p) for p in (OUT/'results').rglob('*') if p.is_file()}
    receipt=dict(status='PASS',utc=utc(),smoke=smoke,images=n,models=105,prediction_rows=n*105,counts=dict(COUNTS),new_optimizer_updates=0,
        code_sha256=bound_code(),input_manifest_sha256=sha(OUT/'input_manifest.json'),model_manifest_sha256=sha(ROOT/'model_manifest.json'),policy_sha256=sha(ROOT/'frozen_policy.json'),files_sha256=files)
    write(OUT/'completion_receipt.json',receipt);write(OUT/'worker_exit.json',dict(exit_code=0,utc=utc()));emit('completed',new_optimizer_updates=0)
    if not smoke:
        archive=ROOT/'results_compact.tar.gz'
        with tarfile.open(archive,'w:gz',compresslevel=1) as t:
            for p in sorted((OUT/'results').rglob('*')):
                if p.is_file():t.add(p,arcname='results/'+p.relative_to(OUT/'results').as_posix(),recursive=False)
            for name in ['completion_receipt.json','worker_exit.json','input_manifest.json','journal.jsonl']:t.add(OUT/name,arcname=name,recursive=False)
        write(ROOT/'results_archive_receipt.json',dict(status='PASS',bytes=archive.stat().st_size,sha256=sha(archive),images=n,models=105,new_optimizer_updates=0))

if __name__=='__main__':
    import argparse
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');args=a.parse_args()
    try:main(args.smoke)
    except BaseException:
        if OUT:
            write(OUT/'failure.json',dict(status='FAILED_NO_AUTOMATIC_RETRY',utc=utc(),counts=dict(COUNTS),traceback=traceback.format_exc()))
            write(OUT/'worker_exit.json',dict(exit_code=1,utc=utc(),counts=dict(COUNTS)))
        raise
