"""Read-only fixed-final inference. No optimizer and no training imports executed."""
from pathlib import Path
import collections, datetime, fcntl, gc, hashlib, json, os, sys, tarfile, time, traceback
ROOT=Path(__file__).resolve().parent
PKG=Path('/root/autodl-tmp/aurora_ablation_20261104/aurora_b_cloud')
ORIGINAL=Path('/root/autodl-tmp/qwen_unfreeze_20261105')
FAST=Path('/root/autodl-tmp/qwen_unfreeze_fast_v2_20261105')
os.environ['AURORA_BASE']=str(PKG);os.environ['AURORA_ORIGINAL']=str(ORIGINAL)
sys.path.insert(0,str(PKG));sys.path.insert(0,str(ORIGINAL));sys.path.insert(0,str(FAST))
import numpy as np
import torch
from PIL import Image
from common import canonical, state_digest
from model import Model, boxes, valid_grid
from encoder import Encoder
from online import Online
from fast_online import FastOnline
from runtime import idle_gpu

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def emit(event,**kw):
    r=dict(event=event,utc=utc(),counts=dict(COUNTS),**kw)
    with (ROOT/'journal.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
    write(ROOT/'status.json',r);print(json.dumps(r,ensure_ascii=False),flush=True)
COUNTS=collections.Counter()

@torch.no_grad()
def predict(net,feature,c):
    COUNTS['head_images_started']+=len(feature)
    o=net(feature);bb=boxes(o['boxes'],c).reshape(len(feature),196,4).clamp(0,1)
    scores=o['objectness'].sigmoid()[:,0].flatten(1).masked_fill(~valid_grid(feature.device)[None],-1)
    assert all(torch.isfinite(o[k]).all() for k in ('objectness','boxes','P','class_score'))
    result=[]
    for sc,b,logit in zip(scores,bb,o['class_score']):
        selected=[]
        order=torch.argsort(sc,descending=True,stable=True)
        for ix in order.tolist():
            if float(sc[ix])<c['threshold']:break
            q=b[ix]
            if bool((q[2]>q[0])&(q[3]>q[1])):
                selected=[dict(xyxy=(q*440).tolist(),score=float(sc[ix]),grid_index=ix)];break
        result.append(dict(predictions=selected,classification_logit=float(logit)))
    COUNTS['head_images_completed']+=len(feature)
    return result,dict(objectness=o['objectness'][:,0].sigmoid().cpu().numpy(),P=o['P'].cpu().numpy(),boxes_normalized_xyxy=bb.cpu().numpy())

def check_parity(actual,reference,policy):
    assert len(actual)==len(reference)==policy['parity_reference_images']
    maxlog=max(abs(a['classification_logit']-r['classification_logit']) for a,r in zip(actual,reference))
    np.testing.assert_allclose([a['classification_logit'] for a in actual],[r['classification_logit'] for r in reference],
                               atol=policy['parity_logit_atol'],rtol=policy['parity_logit_rtol'])
    maxbox=0.
    for a,r in zip(actual,reference):
        assert len(a['predictions'])==len(r['predictions'])
        assert (a['classification_logit']>=0)==(r['classification_logit']>=0)
        if a['predictions']:
            aa,rr=a['predictions'][0],r['predictions'][0]
            assert aa['grid_index']==rr['grid_index']
            np.testing.assert_allclose(aa['xyxy'],rr['xyxy'],atol=policy['parity_box_atol_original_px'],rtol=0)
            maxbox=max(maxbox,max(abs(x-y) for x,y in zip(aa['xyxy'],rr['xyxy'])))
    return dict(status='PASS',reference_images=len(reference),max_absolute_logit_difference=maxlog,max_absolute_box_difference_px=maxbox)

def verify_weight(path,refs):
    relative=path.relative_to('/root/autodl-tmp').as_posix();expected=refs[relative]
    assert sha(path)==expected,'Fixed-final weight SHA mismatch '+str(path)
    return expected

def save_model(job,model_id,seed,records,arrays,parity,before,weight,weight_sha,trained,encoder_counts):
    assert len(records)==50 and len({r['key'] for r in records})==50
    folder=ROOT/'results'/job;folder.mkdir(exist_ok=False)
    write(folder/'predictions.json',records)
    np.savez_compressed(folder/'raw_maps.npz',**{k:np.concatenate([a[k] for a in arrays]) for k in arrays[0]})
    assert sha(weight)==weight_sha,'Source checkpoint changed during inference'
    receipt=dict(status='PASS',job=job,configuration=model_id,seed=seed,images=50,new_optimizer_updates=0,
                 source_weight=str(weight),source_weight_sha256_before_after=weight_sha,task_state_sha256_before_after=before,
                 classifier_trained=trained,parity=parity,encoder_counts=encoder_counts,
                 empty_boxes=sum(not r['predictions'] for r in records),predicted_positive=sum(r['classification_logit']>=0 for r in records),
                 predictions_sha256=sha(folder/'predictions.json'),raw_maps_sha256=sha(folder/'raw_maps.npz'))
    write(folder/'inference_receipt.json',receipt);COUNTS['models_completed']+=1
    emit('model_completed',job=job,predicted_boxes=50-receipt['empty_boxes'],predicted_positive=receipt['predicted_positive'])

def main():
    torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    lock=(ROOT/'inference.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu=(Path('/tmp')/('aurora_b_'+canonical(os.environ.get('CUDA_VISIBLE_DEVICES','0'))[:12]+'.lock')).open('a+');fcntl.flock(gpu,fcntl.LOCK_EX|fcntl.LOCK_NB)
    idle_gpu();assert not (ROOT/'results').exists();(ROOT/'results').mkdir()
    rows=read(ROOT/'positive_manifest.json');policy=read(ROOT/'frozen_evaluation_policy.json');refs=read(ROOT/'weight_reference_manifest.json')
    assert len(rows)==50 and all(r['label']==1 and r['width']==r['height']==440 for r in rows)
    for r in rows:assert sha(ROOT/r['image'])==r['image_sha256']
    emit('run_start',pid=os.getpid(),images=50,models=105,policy_sha256=sha(ROOT/'frozen_evaluation_policy.json'))
    positive_images=[]
    for r in rows:
        with Image.open(ROOT/r['image']) as im:positive_images.append(im.convert('RGB'))
    # The historical96 share exactly the signed frozen FP16 visual feature path.
    enc=Encoder(torch.device('cuda:0'));features=[]
    for start in range(0,50,4):
        im=positive_images[start:start+4];COUNTS['shared_frozen_encoder_images_started']+=len(im)
        f=enc.encode(im).half().float().cpu();assert torch.isfinite(f).all();features.append(f)
        COUNTS['shared_frozen_encoder_images_completed']+=len(im)
    features=torch.cat(features);np.save(ROOT/'positive_official_fp16_features.npy',features.numpy().astype(np.float16))
    write(ROOT/'positive_feature_receipt.json',dict(status='PASS',images=50,dtype='float16',sha256=sha(ROOT/'positive_official_fp16_features.npy')))
    del enc;gc.collect();torch.cuda.empty_cache();emit('shared_positive_encoding_completed')
    run=PKG/'runs/20261104_234002';plan=read(run/'plan.json');assert len(plan)==96
    manifest=read(PKG/'data/manifest.json');keymap={r['domain']+'_'+r['id']:r for r in manifest}
    oldbank=np.load(PKG/'data/features.npy',mmap_mode='r',allow_pickle=False)
    for job in plan:
        folder=run/job['job'];weight=folder/'final.pt';h=verify_weight(weight,refs)
        assert read(folder/'completion_receipt.json')['status']=='PASS'
        assert read(run/'process_exits'/(job['job']+'.json'))['exit_code']==0
        cp=torch.load(weight,map_location='cpu',weights_only=False);c=cp['config'];assert c['threshold']==.3
        net=Model(c,job['seed']).cuda();net.load_state_dict(cp['model'],strict=True);net.eval().requires_grad_(False);del cp
        before=state_digest(net);reference=read(folder/'final/predictions.json')[:16]
        ix=[keymap[r['key']]['index'] for r in reference]
        f=torch.from_numpy(np.stack([oldbank[i] for i in ix])).cuda().float()
        check,_=predict(net,f,c);parity=check_parity(check,reference,policy);del f
        records=[];arrays=[]
        for start in range(0,50,16):
            rr=rows[start:start+16];pred,raw=predict(net,features[start:start+len(rr)].cuda(),c)
            records.extend(dict(key=r['key'],image_sha256=r['image_sha256'],label=1,**p) for r,p in zip(rr,pred));arrays.append(raw)
        assert state_digest(net)==before
        save_model(job['job'],job['id'],job['seed'],records,arrays,parity,before,weight,h,
                   c['source_class_weight']!=0 or c['real_class_weight']!=0,dict(shared_official_images=50))
        del net,arrays;gc.collect();torch.cuda.empty_cache()
    del features,oldbank;gc.collect()
    suite=read(FAST/'run/suite_receipt.json');assert suite['status']=='PASS' and suite['completed']==9
    for job in suite['statuses']:
        folder=Path(job['folder']);weight=folder/'final.pt';h=verify_weight(weight,refs)
        cp=torch.load(weight,map_location='cpu',weights_only=False);c=cp['config'];assert c['task']['threshold']==.3
        bank=(Online if job['reused'] else FastOnline)(c);bank.vision.eval()
        assert set(cp['encoder_delta'])==set(bank.allowed)==set(cp['encoder_parameter_names'])
        params=dict(bank.vision.named_parameters())
        with torch.no_grad():
            for name,t in cp['encoder_delta'].items():params[name].copy_(t.to(bank.device))
        bank.vision.requires_grad_(False);bank.train_vision=False
        net=Model(c['task'],c['seed']).cuda();net.load_state_dict(cp['task'],strict=True);net.eval().requires_grad_(False);del cp
        versions={n:p._version for n,p in bank.vision.named_parameters()};before=state_digest(net)
        reference=read(folder/'final/predictions.json')[:16]
        lookup={r['domain']+'_'+r['id']:r['index'] for r in bank.rows}
        ids=[lookup[r['key']] for r in reference];actual=[]
        for start in range(0,16,c['micro_batch']):
            ii=ids[start:start+c['micro_batch']];p,_=predict(net,bank.encode(ii,False),c['task']);actual.extend(p)
        parity=check_parity(actual,reference,policy)
        first=len(bank.rows)
        for i,r in enumerate(rows):
            bank.rows.append(dict(index=first+i,image=str(ROOT/r['image']),domain='positive',id=r['key']))
        records=[];arrays=[]
        for start in range(0,50,c['micro_batch']):
            rr=rows[start:start+c['micro_batch']];ids=list(range(first+start,first+start+len(rr)))
            f=bank.encode(ids,False);pred,raw=predict(net,f,c['task'])
            records.extend(dict(key=r['key'],image_sha256=r['image_sha256'],label=1,**p) for r,p in zip(rr,pred));arrays.append(raw)
        assert versions=={n:p._version for n,p in bank.vision.named_parameters()}
        assert state_digest(net)==before
        assert bank.counts['encoder_images_started']==bank.counts['encoder_images_completed']==66
        COUNTS['own_encoder_images_started']+=bank.counts['encoder_images_started'];COUNTS['own_encoder_images_completed']+=bank.counts['encoder_images_completed']
        save_model(job['job'],job['id'],job['seed'],records,arrays,parity,before,weight,h,True,dict(bank.counts))
        del bank,params,net,f,arrays;gc.collect();torch.cuda.empty_cache()
    assert COUNTS['models_completed']==105
    assert COUNTS['head_images_started']==COUNTS['head_images_completed']==105*(50+16)
    assert COUNTS['shared_frozen_encoder_images_started']==COUNTS['shared_frozen_encoder_images_completed']==50
    assert COUNTS['own_encoder_images_started']==COUNTS['own_encoder_images_completed']==9*(50+16)
    emit('completed',new_optimizer_updates=0)
    outputs={p.relative_to(ROOT).as_posix():sha(p) for p in (ROOT/'results').rglob('*') if p.is_file()}
    receipt=dict(status='PASS',utc=utc(),counts=dict(COUNTS),models=105,positive_images=50,positive_prediction_rows=5250,
                 parity_head_images=1680,new_optimizer_updates=0,new_encoder_forwards=644,
                 source_weights_and_parameters_unchanged=True,positive_manifest_sha256=sha(ROOT/'positive_manifest.json'),
                 policy_sha256=sha(ROOT/'frozen_evaluation_policy.json'),code_sha256=sha(__file__),files_sha256=outputs)
    write(ROOT/'completion_receipt.json',receipt)
    archive=ROOT/'positive_results.tar.gz'
    with tarfile.open(archive,'w:gz',compresslevel=1) as t:
        for p in sorted((ROOT/'results').rglob('*')):
            if p.is_file():t.add(p,arcname=p.relative_to(ROOT).as_posix(),recursive=False)
        for name in ('completion_receipt.json','positive_manifest.json','frozen_evaluation_policy.json','positive_feature_receipt.json','journal.jsonl','preparation_receipt.json','positive_infer.py'):
            t.add(ROOT/name,arcname=name,recursive=False)
    write(ROOT/'archive_receipt.json',dict(status='PASS',bytes=archive.stat().st_size,sha256=sha(archive),new_optimizer_updates=0))

if __name__=='__main__':
    try:
        main();write(ROOT/'worker_exit.json',dict(exit_code=0,utc=utc(),counts=dict(COUNTS)))
    except BaseException:
        write(ROOT/'failure.json',dict(status='FAILED_NO_AUTOMATIC_RETRY',utc=utc(),traceback=traceback.format_exc(),counts=dict(COUNTS)))
        write(ROOT/'worker_exit.json',dict(exit_code=1,utc=utc(),counts=dict(COUNTS)));raise
