import concurrent.futures, hashlib, json, pathlib, shutil, sys, time, urllib.request, urllib.error, re

ROOT = pathlib.Path(sys.argv[1])
ROOT.mkdir(parents=True, exist_ok=True)
for d in ['assets', 'data', 'code', 'review', 'results', 'logs']:
    (ROOT/d).mkdir(exist_ok=True)

def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda:f.read(2**20), b''): h.update(b)
    return h.hexdigest()

def dump(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2), encoding='utf-8')

def fetch(url, path, expected=None):
    if path.exists():
        got=sha(path)
        if expected and not got.startswith(expected): raise RuntimeError('Existing asset hash mismatch: '+str(path))
        return dict(path=str(path),url=url,sha256=got,bytes=path.stat().st_size)
    request=urllib.request.Request(url+'?source_probe='+str(time.time_ns()),headers={'Range':'bytes=0-0','Accept-Encoding':'identity'})
    with urllib.request.urlopen(request,timeout=45) as r:
        cr=r.headers.get('Content-Range','')
        if r.status==206 and re.fullmatch(r'bytes 0-0/\d+',cr):total=int(cr.split('/')[-1])
        else:total=int(r.headers.get('Content-Length','0'))
    if total<=0:raise RuntimeError('No trustworthy source length '+url)
    chunks=path.with_name(path.name+'.chunks');chunks.mkdir(exist_ok=True)
    block=1024*1024
    def piece(i):
        lo=i*block;hi=min(total,(i+1)*block)-1
        q=chunks/(str(i).zfill(5)+'.part')
        if q.exists() and q.stat().st_size==hi-lo+1:return q
        for attempt in range(5):
            try:
                sep='&' if '?' in url else '?'
                req=urllib.request.Request(url+sep+'source_part='+str(i)+'&attempt='+str(attempt)+'&nonce='+str(time.time_ns()),headers={'Range':f'bytes={lo}-{hi}','Accept-Encoding':'identity'})
                with urllib.request.urlopen(req,timeout=45) as r:
                    if r.status!=206 or r.headers.get('Content-Range')!=f'bytes {lo}-{hi}/{total}':raise RuntimeError('Unexpected range response')
                    b=r.read()
                if len(b)!=hi-lo+1:raise RuntimeError('Truncated range')
                p=q.with_name(q.name+'.download_'+str(time.time_ns()));p.write_bytes(b);p.rename(q)
                return q
            except Exception:
                if attempt==4:raise
                time.sleep(min(2**attempt,5))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:pieces=list(pool.map(piece,range((total+block-1)//block)))
    part=path.with_name(path.name+'.assembled_'+str(time.time_ns()))
    with part.open('xb') as f:
        for p in pieces:
            with p.open('rb') as g:shutil.copyfileobj(g,f,1024*1024)
    if total!=part.stat().st_size:raise RuntimeError('Assembled length mismatch')
    got=sha(part)
    if expected and not got.startswith(expected):raise RuntimeError('Asset SHA mismatch; retained '+str(part))
    part.rename(path)
    return dict(path=str(path),url=url,sha256=got,bytes=path.stat().st_size)

if (ROOT/'review'/'asset_manifest.json').exists():
    print('Assets already prepared; no overwrite',flush=True)
    raise SystemExit(0)

api='https://api.github.com/repos/openai/CLIP/commits/main'
try:
    with urllib.request.urlopen(api,timeout=30) as r: commit=json.load(r)['sha']
except urllib.error.HTTPError as e:
    if e.code != 403: raise
    commit='main'
    dump(ROOT/'review'/'github_revision_lookup.json',dict(state='API_RATE_LIMIT',status=e.code,fallback='Store raw source locally and pin exact content SHA256; commit not resolved.'))
clipbase='https://raw.githubusercontent.com/openai/CLIP/'+commit+'/'
assets=[
('https://download.pytorch.org/models/fasterrcnn_mobilenet_v3_large_320_fpn-907ea3f9.pth','detector_COCO.pth','907ea3f9'),
('https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt','clip_ViT_B32.pt','40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af'),
(clipbase+'clip/model.py','clip_model.py',None),
(clipbase+'LICENSE','CLIP_LICENSE',None),
('https://raw.githubusercontent.com/pytorch/vision/v0.20.1/LICENSE','TORCHVISION_LICENSE',None),
]
with urllib.request.urlopen('https://huggingface.co/api/models/openai/clip-vit-base-patch32',timeout=30) as r:
    hfcommit=json.load(r)['sha']
for name in ['tokenizer.json','tokenizer_config.json','special_tokens_map.json','vocab.json','merges.txt']:
    assets.append(('https://huggingface.co/openai/clip-vit-base-patch32/resolve/'+hfcommit+'/'+name,name,None))
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
    results=list(pool.map(lambda x:fetch(x[0],ROOT/'assets'/x[1],x[2]),assets))
dump(ROOT/'review'/'asset_manifest.json',dict(clip_commit=commit,tokenizer_revision=hfcommit,assets=results,license_note='CLIP MIT and torchvision BSD included; COCO pretraining is not aurora-specific training.'))
print(json.dumps(dict(state='ASSETS_READY',items=len(results),bytes=sum(x['bytes'] for x in results)),ensure_ascii=True),flush=True)
