import contextlib, datetime, hashlib, importlib.util, json, math, os, pathlib, random, shutil, time
import numpy as np
import torch
import torchvision
from PIL import Image
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn, FasterRCNN_MobileNet_V3_Large_320_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.ops import box_iou, nms

ROOT=pathlib.Path(__file__).resolve().parents[1]
DEVICE=torch.device('cuda:0')

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
def read(rel): return json.loads((ROOT/rel).read_text(encoding='utf-8-sig'))
def asset_root(): return pathlib.Path(read('protocol.json').get('asset_root',str(ROOT/'assets')))
def dump(rel,obj,exclusive=False):
    p=ROOT/rel;p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x' if exclusive else 'w',encoding='utf-8') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def event(kind,**kw):
    d=dict(time=now(),kind=kind,**kw)
    with (ROOT/'results/events.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps(d,ensure_ascii=False,allow_nan=False)+'\n');f.flush();os.fsync(f.fileno())
    print(json.dumps(d,ensure_ascii=True,allow_nan=False),flush=True)
def seed(s):
    random.seed(s);np.random.seed(s);torch.manual_seed(s);torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.set_num_threads(4)
_last_size_check=0
def budget():
    global _last_size_check
    if shutil.disk_usage(ROOT).free<20*2**30: raise RuntimeError('Disk free floor20GiB')
    receipt=read('review/run_start.json')
    cfg=read('protocol.json')
    if time.time()-cfg['budget'].get('wall_anchor_unix',receipt['unix'])>cfg['budget']['wall_seconds']:raise RuntimeError('Wall budget exhausted')
    if time.monotonic()-_last_size_check>60:
        artifact_root=pathlib.Path(cfg.get('artifact_root',str(ROOT)))
        size=sum(p.stat().st_size for p in artifact_root.rglob('*') if p.is_file())
        if size>read('protocol.json')['budget']['disk_bytes']:raise RuntimeError('New artifact4GiB budget exhausted')
        _last_size_check=time.monotonic()
def verify_binding():
    b=read('binding.json')
    for x in b['files']:
        p=pathlib.Path(x['path'])
        if sha(p)!=x['sha256']:raise RuntimeError('Frozen source mismatch '+str(p))
    return sha(ROOT/'binding.json')
def source_image(rec):
    im=Image.open(rec['path']).convert('RGB')
    if list(im.size)!=[rec['width'],rec['height']]:raise RuntimeError('Image dimensions changed')
    return im
def tensor_image(im):return torchvision.transforms.functional.to_tensor(im)
def load_detector(state=None):
    hub=asset_root()/'torch_hub';torch.hub.set_dir(str(hub))
    model=fasterrcnn_mobilenet_v3_large_320_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_320_FPN_Weights.COCO_V1,
        weights_backbone=None,trainable_backbone_layers=3,progress=False,
        min_size=448,max_size=448,box_score_thresh=.001,box_nms_thresh=.5,box_detections_per_img=100)
    model.roi_heads.box_predictor=FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,2)
    if state is not None:model.load_state_dict(state,strict=True)
    return model
def check_state(state):
    for k,v in state.items():
        if torch.is_tensor(v) and (v.is_floating_point() or v.is_complex()) and not torch.isfinite(v).all():
            raise RuntimeError('Nonfinite state '+k)
def ious(a,b):
    if len(a)==0 or len(b)==0:return np.zeros((len(a),len(b)))
    aa=np.asarray(a,dtype=np.float64);bb=np.asarray(b,dtype=np.float64)
    tl=np.maximum(aa[:,None,:2],bb[None,:,:2]);br=np.minimum(aa[:,None,2:],bb[None,:,2:])
    area=np.prod(np.maximum(br-tl,0),axis=-1)
    return area/(np.prod(aa[:,2:]-aa[:,:2],axis=-1)[:,None]+np.prod(bb[:,2:]-bb[:,:2],axis=-1)[None,:]-area+1e-12)
def score_image(gt,pred):
    a=ious(gt,pred);usedg=set();usedp=set();tp=0
    matches=sorted(((float(a[g,p]),g,p) for g in range(len(gt)) for p in range(len(pred))),reverse=True)
    for val,g,p in matches:
        if val>.5 and g not in usedg and p not in usedp:usedg.add(g);usedp.add(p);tp+=1
    hit=bool(a.size and a.max()>.5)
    return dict(tp=tp,fp=len(pred)-tp,fn=len(gt)-tp,any_tp=int(hit),any_fp=int(not hit and bool(pred)),any_fn=int(not hit),gt_count=len(gt),pred_count=len(pred))
def aggregate(records):
    out={}
    for group in ['all','single','multi','negative']:
        rows=[r for r in records if group=='all' or (group=='single' and r['gt_count']==1) or (group=='multi' and r['gt_count']>=2) or (group=='negative' and r['gt_count']==0)]
        tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows)
        atp=sum(r['any_tp'] for r in rows);afp=sum(r['any_fp'] for r in rows);afn=sum(r['any_fn'] for r in rows)
        out[group]=dict(images=len(rows),tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0,
            any_f1=2*atp/(2*atp+afp+afn) if 2*atp+afp+afn else 0,hits=atp,
            fp_per_image=fp/len(rows) if rows else None)
    return out
def filter_boxes(boxes,scores,threshold=.5):
    if not len(boxes):return [],[]
    boxes=torch.as_tensor(boxes,dtype=torch.float32);scores=torch.as_tensor(scores,dtype=torch.float32)
    ok=(scores>=threshold)&torch.isfinite(scores)&torch.isfinite(boxes).all(1)&(boxes[:,2]>boxes[:,0])&(boxes[:,3]>boxes[:,1])
    boxes=boxes[ok];scores=scores[ok]
    if not len(boxes):return [],[]
    keep=nms(boxes,scores,.3)[:10]
    return boxes[keep].tolist(),scores[keep].tolist()
def save_checkpoint(path,obj):
    p=ROOT/path;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise RuntimeError('Refuse overwrite checkpoint '+str(p))
    check_state(obj['model'])
    part=p.with_suffix(p.suffix+'.pending');torch.save(obj,part);part.rename(p)
    event('checkpoint',path=str(path),sha256=sha(p),bytes=p.stat().st_size)

class TextImageEncoder:
    def __init__(self):
        spec=importlib.util.spec_from_file_location('clip_vendor_model',asset_root()/'clip_model.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        # Passing an open Python handle avoids the Windows JIT filename path's
        # inability to open this verified model under a non-ASCII directory.
        with (asset_root()/'clip_ViT_B32.pt').open('rb') as f:
            state=torch.jit.load(f,map_location='cpu').state_dict()
        self.model=module.build_model(state).float().eval().to(DEVICE)
        for p in self.model.parameters():p.requires_grad_(False)
        from transformers import CLIPTokenizerFast
        self.tokenizer=CLIPTokenizerFast.from_pretrained(str(asset_root()),local_files_only=True)
        from torchvision.transforms import Compose,Resize,CenterCrop,ToTensor,Normalize,InterpolationMode
        self.transform=Compose([Resize(224,interpolation=InterpolationMode.BICUBIC),CenterCrop(224),ToTensor(),Normalize((.48145466,.4578275,.40821073),(.26862954,.26130258,.27577711))])
    @torch.no_grad()
    def texts(self,packs):
        result={};counts={}
        for k,clauses in packs.items():
            if not clauses:result[k]=torch.zeros(512);counts[k]=[];continue
            lens=[len(self.tokenizer(x)['input_ids']) for x in clauses]
            if max(lens)>77:raise RuntimeError('CLIP text truncation forbidden '+k)
            ids=self.tokenizer(clauses,padding='max_length',max_length=77,truncation=False,return_tensors='pt')['input_ids'].to(DEVICE)
            with torch.autocast('cuda',dtype=torch.float16):z=self.model.encode_text(ids)
            z=torch.nn.functional.normalize(z.float(),dim=-1).mean(0)
            result[k]=torch.nn.functional.normalize(z,dim=-1).cpu();counts[k]=lens
        return result,counts
    @torch.no_grad()
    def images(self,images):
        if not images:return torch.empty((0,512))
        parts=[]
        for i in range(0,len(images),16):
            x=torch.stack([self.transform(im) for im in images[i:i+16]]).to(DEVICE)
            with torch.autocast('cuda',dtype=torch.float16):z=self.model.encode_image(x)
            parts.append(torch.nn.functional.normalize(z.float(),dim=-1).cpu())
        return torch.cat(parts)
