from pathlib import Path
import json, os, time, hashlib, urllib.request, concurrent.futures, threading, traceback, sys
ROOT=Path(__file__).resolve().parent
ASSETS=ROOT/'assets'/'qwen3_vl_4b'; ASSETS.mkdir(parents=True,exist_ok=True)
META=json.loads((ROOT/'model_source_metadata.json').read_text(encoding='utf-8'))
REV=META['sha']; MODEL='Qwen/Qwen3-VL-4B-Instruct'; START=time.time()
CHUNK=16*1024*1024
LOCK=threading.Lock()
def dump(p,obj):
    tmp=p.with_suffix(p.suffix+'.writing'); tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(tmp,p)
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def small(entry):
    name=entry['rfilename']; dest=ASSETS/name
    def verify(data):
        gitsha=hashlib.sha1(f'blob {len(data)}'.encode()+b'\x00'+data).hexdigest()
        if len(data)!=entry['size'] or gitsha!=entry['blobId']:raise RuntimeError('Official small-asset blob mismatch: '+name)
    source='existing verified bytes'
    if dest.exists():verify(dest.read_bytes())
    else:
        sources=[f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}',f'https://modelscope.cn/models/{MODEL}/resolve/master/{name}']
        last=None
        for attempt in range(4):
            try:
                url=sources[attempt%2]
                with urllib.request.urlopen(url,timeout=40) as response:data=response.read(entry['size']+1)
                verify(data);dest.write_bytes(data);source=url;break
            except Exception as e:last=e
        else:raise RuntimeError(f'Unable to acquire {name}: {last}')
    return {'name':name,'bytes':dest.stat().st_size,'sha256':digest(dest),'official_git_blob_sha1':entry['blobId'],'source':source}
def shard(entry):
    name=entry['rfilename']; size=entry['size']; wanted=entry['lfs']['sha256']; dest=ASSETS/name
    if dest.exists():
        actual=digest(dest)
        if dest.stat().st_size==size and actual==wanted: return {'name':name,'bytes':size,'sha256':actual,'reused_verified':True}
        raise RuntimeError('Existing final asset is not valid; retained: '+name)
    part=ASSETS/(name+'.partial'); statefile=ASSETS/(name+'.chunks.json')
    state={'name':name,'size':size,'expected_sha256':wanted,'chunk_bytes':CHUNK,'done':[]}
    if statefile.exists():
        state=json.loads(statefile.read_text(encoding='utf-8'))
        if state['size']!=size or state['expected_sha256']!=wanted or state['chunk_bytes']!=CHUNK:raise RuntimeError('Partial binding mismatch')
    if not part.exists():
        with part.open('wb') as f:f.truncate(size)
        dump(statefile,state)
    elif part.stat().st_size!=size:raise RuntimeError('Partial size mismatch')
    completed=set(state['done']); count=(size+CHUNK-1)//CHUNK
    def chunk(i):
        if time.time()-START>600:raise TimeoutError('Acquisition wall limit 600 seconds')
        a=i*CHUNK;b=min(size,a+CHUNK)-1
        url=f'https://huggingface.co/{MODEL}/resolve/{REV}/{name}'
        last=None
        for attempt in range(3):
            try:
                req=urllib.request.Request(url,headers={'Range':f'bytes={a}-{b}'})
                with urllib.request.urlopen(req,timeout=45) as r:
                    cr=r.headers.get('Content-Range','')
                    if r.status!=206 or cr!=f'bytes {a}-{b}/{size}':raise RuntimeError('Invalid range response '+cr)
                    total=0
                    with part.open('r+b') as f:
                        f.seek(a)
                        while total < b-a+1:
                            buf=r.read(min(1024*1024,b-a+1-total))
                            if not buf:raise EOFError('Incomplete range')
                            f.write(buf);total+=len(buf)
                        f.flush();os.fsync(f.fileno())
                with LOCK:
                    completed.add(i);state['done']=sorted(completed);dump(statefile,state)
                return
            except Exception as e:
                last=e
                if attempt<2:time.sleep(1+attempt)
        raise RuntimeError(f'{name} chunk {i}: {last}')
    missing=[i for i in range(count) if i not in completed]
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        fs=[ex.submit(chunk,i) for i in missing]
        for fut in concurrent.futures.as_completed(fs):fut.result()
    actual=digest(part)
    if actual!=wanted:raise RuntimeError('Official SHA mismatch; partial retained: '+name)
    os.replace(part,dest)
    return {'name':name,'bytes':size,'sha256':actual,'expected_official_sha256':wanted,'source':'ModelScope official Qwen mirror plus targeted HuggingFace missing-block repair; official full-file SHA verified','chunks':count}
try:
    manifest=Path(json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))['legacy_manifest'])
    records=json.loads(manifest.read_text(encoding='utf-8-sig'))['records']
    selected=[]; dates=set()
    for r in sorted(records,key=lambda x:x['sha256']):
        if r['date'] in dates:continue
        actual=digest(Path(r['path']))
        if actual!=r['sha256']:raise RuntimeError('Source image SHA mismatch')
        selected.append(r);dates.add(r['date'])
        if len(selected)==2:break
    dump(ROOT/'sample_selection.json',{'rule':'sort SHA; first two distinct date groups','source_manifest_sha256':digest(manifest),'records':selected})
    wanted=[e for e in META['siblings'] if e['rfilename'].endswith(('.json','.safetensors','.txt','.jinja'))]
    results=[]
    for e in wanted:
        if not e['rfilename'].endswith('.safetensors'):results.append(small(e))
    print('Small model assets verified; acquiring two weight shards.',flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        for r in ex.map(shard,[e for e in wanted if e['rfilename'].endswith('.safetensors')]):results.append(r)
    dump(ROOT/'asset_manifest.json',{'status':'all_verified','model_id':MODEL,'revision':REV,'elapsed_seconds':time.time()-START,'entries':results})
    print(json.dumps({'status':'all_verified','revision':REV,'seconds':time.time()-START,'files':len(results),'bytes':sum(x['bytes'] for x in results)}),flush=True)
except Exception as e:
    dump(ROOT/('acquisition_failure_'+str(int(time.time()))+'.json'),{'time':time.time(),'error':repr(e),'traceback':traceback.format_exc(),'elapsed_seconds':time.time()-START})
    raise
