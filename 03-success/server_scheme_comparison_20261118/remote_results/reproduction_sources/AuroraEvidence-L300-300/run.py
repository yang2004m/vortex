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
    if not (ROOT/'data/manifest.json').exists():
        from prepare_expansion import main
        main()
    frozen=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    for xs in frozen.values():
        for x in xs:
            assert sha(x['image'])==x['image_sha256'],'Frozen source image changed'
            assert sha(x['annotation'])==x['annotation_sha256'],'Frozen annotation changed'
    print('Reusing immutable expanded manifest; validation/test fixed.',flush=True)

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
        from compare import run as compare_scales
        compare_scales()
if __name__=='__main__':main()
