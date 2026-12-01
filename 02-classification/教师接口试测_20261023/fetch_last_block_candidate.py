from pathlib import Path
import json,sys,urllib.request,concurrent.futures,time,hashlib
r=Path(sys.argv[1]);target=None
for f in r.glob('assets/qwen3_vl_4b/*.chunks.json'):
 d=json.loads(f.read_text());n=(d['size']+d['chunk_bytes']-1)//d['chunk_bytes'];missing=sorted(set(range(n))-set(d['done']))
 if missing:
  if len(missing)!=1 or target:raise RuntimeError('Expected only one missing block')
  target=(f,d,missing[0])
if not target:print('No missing block; no additional transport.');raise SystemExit(0)
f,d,i=target;start=i*d['chunk_bytes'];end=min(d['size'],start+d['chunk_bytes']);rev=json.loads((r/'model_source_metadata.json').read_text())['sha'];beg=time.time();base=f'https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/resolve/{rev}/{d["name"]}?download=true'
def fetch(k):
 a=start+k*1048576;b=min(end,a+1048576)-1
 for attempt in range(2):
  try:
   with urllib.request.urlopen(urllib.request.Request(base,headers={'Range':f'bytes={a}-{b}','Cache-Control':'no-cache'}),timeout=25) as response:
    if response.status!=206 or response.headers.get('Content-Range')!=f'bytes {a}-{b}/{d["size"]}':raise RuntimeError('Unexpected range')
    data=response.read(b-a+2)
    if len(data)!=b-a+1:raise RuntimeError('Incomplete subblock')
    return k,data
  except Exception:
   if attempt:raise
n=(end-start+1048575)//1048576
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:parts=sorted(ex.map(fetch,range(n)))
data=b''.join(x[1] for x in parts)
assert len(data)==end-start
p=r/'assets'/'qwen3_vl_4b'/(d['name']+f'.block{i}.candidate')
p.write_bytes(data)
receipt={'file':d['name'],'block':i,'start':start,'bytes':len(data),'candidate':str(p),'sha256':hashlib.sha256(data).hexdigest(),'seconds':time.time()-beg,'transport':'official HF download=true; 1MiB subranges; candidate only; not installed while main downloader runs'}
(r/'last_block_candidate_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps(receipt))
