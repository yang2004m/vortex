import argparse, json, sys, hashlib, random, re, math, time, os
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','2')
os.environ.setdefault('MKL_NUM_THREADS','2')
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
SOURCE=Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/data/杨卓强审核')
SEED=20261117
for directory in ['data','cache','results','figures','checkpoints','logs','utils']:
    (ROOT/directory).mkdir(exist_ok=True)

def dump(p,o):
    Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def norm(x):return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-8)
def iou(a,b):
    a=np.asarray(a);b=np.asarray(b)
    lo=np.maximum(a[..., :2],b[..., :2]);hi=np.minimum(a[...,2:],b[...,2:])
    inter=np.maximum(hi-lo,0).prod(-1)
    aa=np.maximum(a[...,2:]-a[...,:2],0).prod(-1);bb=np.maximum(b[...,2:]-b[...,:2],0).prod(-1)
    return inter/np.maximum(aa+bb-inter,1e-8)

def clean_description(t):
    # Absolute whole-image location is metadata, not crop-relative semantics.
    t=re.sub(r'\b(?:slightly |just )?(?:left|right|above|below) of (?:the image )?center\b','',t,flags=re.I)
    t=re.sub(r'\b(?:upper|lower)[- ]central\b','local',t,flags=re.I)
    return re.sub(r'\s+',' ',t).strip()

def clean_explanation(t):
    parts=re.split(r'(?<=[.!?])\s+',t)
    kept=[];removed=[]
    for part in parts:
        # Exclude explicit teacher verdicts, not just JSON label fields.
        if re.search(r'\bvortex\b|\bnon[- ]vortex\b|\btrue\b|\bfalse\b|prediction|judg(?:e)?ment|selected|cho(?:ose|sen)',part,re.I):removed.append(part)
        else:kept.append(part)
    return ' '.join(kept).strip(),removed

def prepare():
    if (ROOT/'data/manifest.json').exists():
        frozen=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
        for xs in frozen.values():
            for x in xs:
                assert sha(x['image'])==x['image_sha256'],'Frozen source image changed'
                assert sha(x['annotation'])==x['annotation_sha256'],'Frozen annotation changed; use a new experiment version'
        print('Reusing immutable input manifest; no resampling.',flush=True)
        return
    rng=random.Random(SEED);by={};invalid=[]
    for group in ['001','002']:
        pool=[]
        for f in sorted((SOURCE/'output_evidence_v2/train'/group).glob('*.json')):
            if f.stem.endswith('_review'):continue
            d=json.loads(f.read_text(encoding='utf-8-sig'))
            if 'model_regions' not in d:continue
            image=SOURCE/'image/train'/group/d['image_file']
            if not image.exists():invalid.append(str(image));continue
            day=re.search(r'N(\d{8})G',d['image_file'])
            if not day:invalid.append(str(f));continue
            with Image.open(image) as im:w,h=im.size
            regs=[]
            for r in d['model_regions']:
                b=np.asarray(r['bbox_xyxy_pixels'],dtype=float)/[w,h,w,h]
                if not (np.isfinite(b).all() and (b>=0).all() and (b<=1).all() and (b[2:]>b[:2]).all()):continue
                desc=clean_description(r.get('description_en',''))
                exp,removed=clean_explanation(r.get('explanation_en',''))
                if not desc:continue
                regs.append(dict(region_id=r['region_id'],box=b.tolist(),description=desc,explanation=exp,explanation_raw=r.get('explanation_en',''),removed_verdict_sentences=removed,explanation_fallback=not bool(exp)))
            if regs:pool.append(dict(id=group+'/'+f.stem,group=group,day=day[1],image=str(image),annotation=str(f),image_sha256=sha(image),annotation_sha256=sha(f),size=[w,h],regions=regs))
        by[group]=pool
    # Shuffle dates then take one image/day before taking additional images.
    def diverse(pool,n):
        buckets={}
        for x in pool:buckets.setdefault(x['day'],[]).append(x)
        days=list(buckets);rng.shuffle(days)
        for xs in buckets.values():rng.shuffle(xs)
        out=[]
        while len(out)<n and any(buckets.values()):
            for day in days:
                if buckets[day] and len(out)<n:out.append(buckets[day].pop())
        assert len(out)==n,(len(out),n)
        return out
    train=diverse(by['002'],90)+diverse(by['001'],10)
    days={x['day'] for x in train};hashes={x['image_sha256'] for x in train}
    remaining=[x for xs in by.values() for x in xs if x['day'] not in days and x['image_sha256'] not in hashes]
    val=diverse(remaining,20);vdays={x['day'] for x in val};vhash={x['image_sha256'] for x in val}
    test=diverse([x for x in remaining if x['day'] not in vdays and x['image_sha256'] not in vhash],20)
    splits={'train':train,'val':val,'test':test}
    for split,xs in splits.items():
        for x in xs:x['split']=split
    # Duplicate-source connected components cannot cross splits.
    for key in ['day','image_sha256']:
        for a,b in [('train','val'),('train','test'),('val','test')]:
            assert not ({x[key] for x in splits[a]} & {x[key] for x in splits[b]})
    assert len({x['image_sha256'] for x in train})==100,'Training exact duplicates require reselection'
    dump(ROOT/'data/manifest.json',splits)
    audit={'seed':SEED,'images':{k:len(v) for k,v in splits.items()},'regions':{k:sum(len(x['regions']) for x in v) for k,v in splits.items()},'training_groups':{'002':90,'001':10},'days':{k:len({x['day'] for x in v}) for k,v in splits.items()},'invalid_or_missing':invalid,'supervision_fields':['image','box','description_en','explanation_en_after_verdict_removal'],'class_labels_used':False,'evaluation_truth':'Unreviewed JSON proposal boxes; not expert vortex detection truth','explanation_fallbacks':sum(r['explanation_fallback'] for xs in splits.values() for x in xs for r in x['regions'])}
    dump(ROOT/'results/data_audit.json',audit);print(json.dumps(audit,ensure_ascii=True),flush=True)

def candidates(w,h):
    boxes=[]
    for scale in [64,110,176]:
        sx=min(w,round(scale*w/440));sy=min(h,round(scale*h/440))
        xs=list(range(0,max(1,w-sx+1),max(1,round(sx*.75))))
        ys=list(range(0,max(1,h-sy+1),max(1,round(sy*.75))))
        xs=sorted(set(xs+[w-sx]));ys=sorted(set(ys+[h-sy]))
        for y in ys:
            for x in xs:boxes.append([x/w,y/h,(x+sx)/w,(y+sy)/h])
    return np.unique(np.round(boxes,7),axis=0).astype('float32')

def items():
    d=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    return [x for k in ['train','val','test'] for x in d[k]]

QUERIES=['A local auroral arc curves back into a curled structure with an inner returning strand.',
 'A localized auroral vortex-like curl with a returning arc around an interior dark gap.',
 'An ordinary smooth auroral arc without a local returning structure.',
 'Parallel auroral bands with separate wave-like folds along their edges.']

def encoder():
    # Reuse the verified official local model wrapper; write caches only here.
    sys.path.insert(0,'/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_qwen_embedding_study/src')
    from load_qwen_embedding import Qwen3VLEmbeddingEncoder
    return Qwen3VLEmbeddingEncoder('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/Qwen3-VL-Embedding-2B',dtype='float16',max_length=2048,min_pixels=4096,max_pixels=262144,cache_dir=str(ROOT/'cache/content'),attn_implementation='sdpa')

def encode_one(enc,x,path):
    with Image.open(x['image']) as im:im=im.convert('RGB')
    w,h=im.size;b=candidates(w,h)
    def crop(z):return im.crop((math.floor(z[0]*w),math.floor(z[1]*h),math.ceil(z[2]*w),math.ceil(z[3]*h)))
    vs=[]
    # Chunk files per image ensure restartability without holding huge PIL lists.
    for start in range(0,len(b),8):vs.append(enc.encode_images([crop(z) for z in b[start:start+8]],batch_size=2,kind='candidate',use_cache=True))
    regs=x['regions'];rb=np.asarray([r['box'] for r in regs],dtype='float32')
    desc=[r['description'] for r in regs];exp=[r['explanation'] or r['description'] for r in regs]
    raw=[r['explanation_raw'] for r in regs]
    payload=dict(candidates=b,visual=np.concatenate(vs),global_visual=enc.encode_images([im],batch_size=1,kind='global'),crop_visual=enc.encode_images([crop(z) for z in rb],batch_size=2,kind='target_crop'),description=enc.encode_texts(desc,batch_size=2,kind='description'),explanation=enc.encode_texts(exp,batch_size=2,kind='explanation_clean'),explanation_raw=enc.encode_texts(raw,batch_size=2,kind='explanation_raw'),boxes=rb)
    np.savez_compressed(path,**payload)

def encode(smoke=False):
    enc=encoder();xs=items()[:1] if smoke else items()
    np.save(ROOT/'cache/query_embeddings.npy',enc.encode_texts(QUERIES,batch_size=2,kind='queries'))
    for n,x in enumerate(xs):
        path=ROOT/'cache'/(x['id'].replace('/','__')+'.npz')
        if not path.exists():encode_one(enc,x,path)
        print(f'encoded {n+1}/{len(xs)} {x["id"]}',flush=True)
    dump(ROOT/'results/encoder.json',enc.describe())

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--stage',choices=['prepare','smoke','encode','train','analyze','all'],default='all');args=parser.parse_args()
    if args.stage in ['prepare','all']:prepare()
    if args.stage in ['smoke','encode','all']:encode(args.stage=='smoke')
    if args.stage=='smoke':
        from train import smoke
        smoke()
    if args.stage in ['train','all']:
        from train import run
        run()
    if args.stage in ['analyze','all']:
        from analyze import run
        run()
if __name__=='__main__':main()
