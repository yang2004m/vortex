import concurrent.futures as cf, hashlib, json, os, re, time
from pathlib import Path
import requests
ROOT=Path('/root/autodl-tmp/qwen/wheels');ROOT.mkdir(exist_ok=True)
def metadata(name,version):
    for i in range(8):
        try:
            r=requests.get(f'https://pypi.org/pypi/{name}/{version}/json',timeout=30);r.raise_for_status();return r.json()
        except Exception:
            if i==7:raise
            time.sleep(2)
def fetch(meta):
    files=[f for f in meta['urls'] if f['filename'].endswith('.whl') and ('manylinux' in f['filename'] or 'linux_x86_64' in f['filename']) and 'x86_64' in f['filename'] and ('cp312' in f['filename'] or 'py3-none' in f['filename'])]
    f=files[0]; dest=ROOT/f['filename'];size=f['size']
    if dest.exists() and dest.stat().st_size==size:return
    url=f['url'].replace('https://files.pythonhosted.org/packages/','https://mirrors.aliyun.com/pypi/packages/')
    part=dest.with_suffix('.part')
    with open(part,'wb') as out:out.truncate(size)
    def segment(start):
        end=min(start+16*1024**2,size)-1
        for attempt in range(12):
            try:
                with requests.get(url,headers={'Range':f'bytes={start}-{end}'},timeout=(15,30),stream=True) as r:
                    if r.status_code!=206:raise RuntimeError(f'Range unsupported {r.status_code}')
                    pos=start
                    with open(part,'r+b') as out:
                        out.seek(start)
                        for chunk in r.iter_content(256*1024):
                            if pos+len(chunk)>end+1:raise RuntimeError('oversize')
                            out.write(chunk);pos+=len(chunk)
                    if pos!=end+1:raise RuntimeError('short read')
                return
            except Exception:
                if attempt==11:raise
                time.sleep(1)
    print('FETCH',dest.name,size,flush=True)
    with cf.ThreadPoolExecutor(12) as pool:list(pool.map(segment,range(0,size,16*1024**2)))
    h=hashlib.sha256()
    with open(part,'rb') as inp:
        while b:=inp.read(8*1024**2):h.update(b)
    assert h.hexdigest()==f['digests']['sha256'],dest
    part.rename(dest);print('VERIFIED',dest.name,flush=True)
jobs=json.loads(Path('/root/autodl-tmp/qwen/wheel_manifest.json').read_text())
with cf.ThreadPoolExecutor(3) as pool:list(pool.map(fetch,jobs))
print('ALL_WHEELS_DONE',flush=True)
