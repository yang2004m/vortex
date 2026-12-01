import concurrent.futures,hashlib,json,time,urllib.request
from pathlib import Path
ROOT=Path('/root/autodl-tmp/aurora_hvrg_20261115')
items=[
('Qwen3-VL-4B','model-00001-of-00002.safetensors','Qwen/Qwen3-VL-4B-Instruct','ebb281ec70b05090aa6165b016eac8ec08e71b17','30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9',4967229296),
('Qwen3-VL-4B','model-00002-of-00002.safetensors','Qwen/Qwen3-VL-4B-Instruct','ebb281ec70b05090aa6165b016eac8ec08e71b17','046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6',3908490048),
('Qwen3-VL-Embedding-2B','model.safetensors','Qwen/Qwen3-VL-Embedding-2B','9f2f7e710d6d81056aa5c0a4f04764fec6bb7bda','c73fa9caeddeb3ff831d46c085a7a5708343248ca777e90f2d486964464509c1',4255140312)]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
def run(item):
 model,name,repo,revision,expected,total=item
 path=ROOT/'models'/model/name;part=path.with_suffix(path.suffix+'.partial')
 if path.exists() and sha(path)==expected:return dict(name=name,model=model,sha256=expected,status='verified')
 for attempt in range(8):
  try:
   offset=part.stat().st_size if part.exists() else 0
   if offset<total:
    req=urllib.request.Request(f'https://hf-mirror.com/{repo}/resolve/{revision}/{name}',headers={'Range':f'bytes={offset}-','User-Agent':'HVRG-reproducible-deployment'})
    with urllib.request.urlopen(req,timeout=120) as response:
     mode='ab' if response.status==206 and offset else 'wb'
     if mode=='wb':offset=0
     with part.open(mode) as f:
      last=time.monotonic()
      while True:
       b=response.read(4*1024*1024)
       if not b:break
       f.write(b);offset+=len(b)
       if time.monotonic()-last>25:print(json.dumps(dict(model=model,file=name,bytes=offset,total=total)),flush=True);last=time.monotonic()
   if part.stat().st_size!=total:raise ValueError('incomplete size')
   actual=sha(part)
   if actual!=expected:raise ValueError('SHA256 mismatch')
   part.replace(path)
   print(json.dumps(dict(model=model,file=name,status='verified',sha256=actual)),flush=True)
   return dict(model=model,name=name,status='verified',sha256=actual,revision=revision)
  except Exception as e:
   print(json.dumps(dict(model=model,file=name,attempt=attempt+1,error=type(e).__name__)),flush=True)
   time.sleep(min(10,attempt+1))
 raise RuntimeError('model download failed: '+name)
try:
 with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:result=list(pool.map(run,items))
 (ROOT/'deploy/model_download_status.json').write_text(json.dumps(dict(status='complete',files=result),indent=2))
except Exception as e:
 (ROOT/'deploy/model_download_status.json').write_text(json.dumps(dict(status='failed',error=str(e)),indent=2));raise
