import collections,gc,hashlib,json,os,shutil,sys,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from scipy import ndimage
R=Path(__file__).resolve().parent;W=Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace');MODEL=Path('/root/autodl-tmp/qwen/models/Qwen3-VL-Embedding-2B')
torch.set_num_threads(8);torch.backends.cuda.matmul.allow_tf32=False
for d in ['features','predictions','completed','acks']:(R/d).mkdir(exist_ok=True)
def dump(path,obj):
    text=json.dumps(obj,ensure_ascii=False,indent=2);temp=path.with_name(path.name+'.tmp');temp.write_text(text,encoding='utf-8');temp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()
manifest=json.loads((R/'manifest.json').read_text(encoding='utf-8'));rows=manifest['images'];total=len(rows)
sys.path.insert(0,str(W/'predict_boxes_all_schemes/code'));import run_msp as msp
msp.DEVICE=torch.device('cuda');data=msp.load_bundle(with_candidates=False);tau=float(msp.load_config('model')['scoring']['temperature']);msps=[msp.load_scorer(data,'A7',f,0,tau) for f in range(5)];msp_texts=[(torch.tensor(s._texts[data.pos_cols]/tau,device='cuda'),torch.tensor(s._texts[data.neg_cols]/tau,device='cuda')) for s in msps]
from models.adapters import ClassPrototypeModel
d8s=[];weights=[]
for fold in range(5):
    p=W/'AuroraAlign-CDG/checkpoints/baseline/E3'/f'fold{fold}_seed0.pt';state=torch.load(p,map_location='cpu',weights_only=True);hidden,dim=state['image.fc1.weight'].shape;model=ClassPrototypeModel(dim=dim,hidden=hidden).cuda().eval();model.load_state_dict(state);d8s.append(model)
    weights.append({'fold':fold,'d8_sha256':sha(p),'msp_sha256':sha(W/'AuroraAlign-MSP/checkpoints/full/A7'/f'fold{fold}_seed0.pt')})
sys.path.insert(0,str(MODEL));from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
encoder=Qwen3VLEmbedder(model_name_or_path=str(MODEL),torch_dtype=torch.bfloat16,attn_implementation='sdpa',max_length=8192,min_pixels=4096,max_pixels=1843200)
backend='sdpa'
if (R/'use_varlen.flag').exists():
    validation=json.loads((R/'varlen_validation.json').read_text());assert validation['max_abs_error']==0
    from vision_varlen import enable
    enable();backend='pytorch_native_packed_vision_attention'
config={'model':str(MODEL),'encoder_dtype':'BF16','export_dtype':'float32','feature_dimension':2048,'vision_attention_backend':backend,'older_shards_without_backend_field':'sdpa; validation on 52 mixed-size images found exactly identical output vectors','normalization':'Float32 L2 normalization after official pooling','scales_pixels':[64,110,176],'strides_pixels':[32,55,88],'fov':'Original circular_fov_mask: threshold0.02*p99, closing9x9, central/largest component, fill holes; retain >=5% valid area','nms_iou':.3,'topk':5,'heads':['MSP A7','D8'],'ensemble':'mean of 5 seed0 fold checkpoints','directory_labels_used':False,'scores_are_probabilities':False,'weights':weights,'images':total,'shard_images':32,'patch_batch_size':1024,'warning':'Candidate localization proposals; no calibrated rejection threshold. Dataset may overlap historical training images. No generalization metric is computed.'}
dump(R/'inference_config.json',config)
def fov(im):
    a=np.asarray(im,dtype=np.float64).mean(2);raw=a>max(.02*np.percentile(a,99),1e-6);closed=ndimage.binary_closing(raw,structure=np.ones((9,9),bool));lab,n=ndimage.label(closed)
    if n==0:return raw
    cy,cx=np.array(a.shape)//2;component=lab[cy,cx]
    if component==0:component=int(np.argmax(ndimage.sum(closed,lab,range(1,n+1))))+1
    return ndimage.binary_fill_holes(lab==component)
def windows(im):
    w,h=im.size;mask=fov(im);boxes=[];scales=[]
    for size in [64,110,176]:
        if size>min(w,h):continue
        stride=size//2;xs=list(range(0,w-size+1,stride));ys=list(range(0,h-size+1,stride))
        if xs[-1]!=w-size:xs.append(w-size)
        if ys[-1]!=h-size:ys.append(h-size)
        for y in ys:
            for x in xs:
                if mask[y:y+size,x:x+size].mean()>=.05:boxes.append([x,y,x+size,y+size]);scales.append(size)
    return boxes,scales
def encode(items,batch=1024):
    result=[]
    def run(part):
        try:
            with torch.inference_mode():v=encoder.process(part).float();v=torch.nn.functional.normalize(v,dim=1);v=v.cpu().numpy()
            assert np.isfinite(v).all();return v
        except torch.cuda.OutOfMemoryError:
            gc.collect();torch.cuda.empty_cache()
            if len(part)==1:raise
            mid=len(part)//2;return np.concatenate([run(part[:mid]),run(part[mid:])])
    for i in range(0,len(items),batch):result.append(run(items[i:i+batch]))
    return np.concatenate(result) if result else np.empty((0,2048),np.float32)
@torch.inference_mode()
def score(emb):
    if not len(emb):return np.empty((0,5),np.float32),np.empty((0,5),np.float32)
    x=torch.from_numpy(emb).cuda();a=[];b=[]
    for i,model in enumerate(msps):
        h=model.model.project_image(x);tp,tn=msp_texts[i];a.append((torch.logsumexp(h@tp.T,dim=1)-torch.logsumexp(h@tn.T,dim=1)).cpu().numpy())
    for model in d8s:
        h,p,n=model(x);b.append((h@p-h@n).cpu().numpy())
    return np.stack(a,1),np.stack(b,1)
def top(boxes,scores):
    if not len(boxes):return []
    b,s=msp.C.topk_boxes(boxes,scores,k=5,iou=.3)
    return [{'rank':i+1,'box_xyxy_pixels':[float(x) for x in box],'score':float(v)} for i,(box,v) in enumerate(zip(b,s))]
started=time.time();shardcount=(total+31)//32
for shard,start in enumerate(range(0,total,32)):
    name=f'shard_{shard:04d}';meta=R/'completed'/f'{name}.json'
    if meta.exists():print('RESUME_SKIP',name,flush=True);continue
    while shutil.disk_usage(R).free<1500*1024**2:print('WAIT_FOR_LOCAL_BACKUP_SPACE',flush=True);time.sleep(20)
    chunk=rows[start:start+32];ims=[];crops=[];boxes=[];owners=[];scales=[];t=time.time()
    for r in chunk:
        src=R/r['asset'];assert sha(src)==r['sha256'],r['id']
        with Image.open(src) as im:im=im.convert('RGB')
        ims.append(im);bs,ss=windows(im);crops.extend({'image':im.crop(tuple(b))} for b in bs);boxes.extend(bs);scales.extend(ss);owners.extend([r['index']]*len(bs))
    full=encode([{'image':im} for im in ims],16);z=encode(crops);mspfolds,d8folds=score(z);mspmean=mspfolds.astype(np.float64).mean(1).astype(np.float32);d8mean=d8folds.astype(np.float64).mean(1).astype(np.float32)
    if shard==0 and len(z):
        reference=msps[0].score_embeddings(z[:32]);diff=float(np.max(np.abs(reference-mspfolds[:32,0])));assert diff<.001,diff;dump(R/'scorer_validation.json',{'MSP_GPU_vs_audited_scorer_max_error':diff,'checked_vectors':min(32,len(z))})
    boxes=np.array(boxes,dtype=np.int16).reshape(-1,4);owners=np.array(owners,dtype=np.int32);records=[]
    for r in chunk:
        ix=owners==r['index'];records.append({'index':r['index'],'id':r['id'],'source_relative_path':r['source_relative_path'],'size_wh':r['size_wh'],'sha256':r['sha256'],'candidate_count':int(ix.sum()),'MSP':top(boxes[ix],mspmean[ix]),'D8':top(boxes[ix],d8mean[ix]),'feature_shard':name+'.npz'})
    fp=R/'features'/f'{name}.npz';tmp=fp.with_name(fp.name+'.tmp')
    with tmp.open('wb') as f:np.savez_compressed(f,image_indices=np.array([r['index'] for r in chunk]),image_ids=np.array([r['id'] for r in chunk]),full_image_features=full,candidate_features=z,candidate_image_index=owners,boxes_xyxy=boxes,scales_pixels=np.array(scales,dtype=np.int16),msp_scores=mspmean,d8_scores=d8mean,msp_scores_by_fold=mspfolds,d8_scores_by_fold=d8folds)
    tmp.replace(fp);pp=R/'predictions'/f'{name}.json';dump(pp,records)
    summary={'shard':shard,'name':name,'images':len(chunk),'image_indices':[r['index'] for r in chunk],'candidate_count':len(z),'seconds':round(time.time()-t,2),'vision_attention_backend':backend,'feature_path':str(fp.relative_to(R)),'feature_bytes':fp.stat().st_size,'feature_sha256':sha(fp),'prediction_path':str(pp.relative_to(R)),'prediction_bytes':pp.stat().st_size,'prediction_sha256':sha(pp)};dump(meta,summary)
    dump(R/'progress.json',{'completed_images':start+len(chunk),'total_images':total,'completed_shards':shard+1,'total_shards':shardcount,'elapsed_seconds':round(time.time()-started,1),'last_shard_seconds':summary['seconds'],'last_shard_candidates':len(z),'free_disk_gib':round(shutil.disk_usage(R).free/1024**3,2)})
    print('COMPLETED',start+len(chunk),total,'shard_seconds',summary['seconds'],'candidates',len(z),flush=True)
    for im in ims:im.close()
    for c in crops:c['image'].close()
    del full,z,mspfolds,d8folds,mspmean,d8mean,crops;gc.collect()
(R/'inference.done').touch();print('ALL_INFERRED',total,flush=True)
