from pathlib import Path
import json,sys,time,hashlib,os
r=Path(sys.argv[1]);a=r/'assets'/'qwen3_vl_4b';meta=json.loads((r/'model_source_metadata.json').read_text());statepath=a/'model-00001-of-00002.safetensors.chunks.json';s=json.loads(statepath.read_text());candidate=a/'last_block_curl.candidate'
if not (a/s['name']).exists():
 data=candidate.read_bytes();assert len(data)==16777216
 with (a/(s['name']+'.partial')).open('r+b') as f:f.seek(189*s['chunk_bytes']);f.write(data);f.flush();os.fsync(f.fileno())
 s['done']=sorted(set(s['done'])|{189});statepath.write_text(json.dumps(s,indent=2),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(16*1024*1024),b''):h.update(b)
 return h.hexdigest()
entries=[]
for e in meta['siblings']:
 name=e['rfilename']
 if not name.endswith(('.json','.safetensors','.txt','.jinja')):continue
 p=a/name
 if not p.exists():p=a/(name+'.partial')
 assert p.stat().st_size==e['size'],name
 actual=sha(p)
 if 'lfs' in e:
  assert actual==e['lfs']['sha256'],('OFFICIAL SHA MISMATCH',name,actual)
 else:
  blob=p.read_bytes();assert hashlib.sha1(f'blob {len(blob)}'.encode()+b'\x00'+blob).hexdigest()==e['blobId'],name
 if p.name.endswith('.partial'):os.replace(p,a/name)
 entries.append({'name':name,'bytes':e['size'],'sha256':actual,'official_lfs_sha256':e.get('lfs',{}).get('sha256'),'official_git_blob_sha1':e['blobId'],'sources':'official HF metadata; ModelScope ranges; official HF missing ranges; native ModelScope API last 16MiB; full-file official digest verified'})
 print('verified '+name,flush=True)
out={'status':'all_verified','model_id':'Qwen/Qwen3-VL-4B-Instruct','revision':meta['sha'],'verification_unix':time.time(),'entries':entries,'repair_records':['targeted_primary_repair_receipt.json','primary_downloader_stop_receipt.json','logs/last_block_curl_headers.txt'],'no_teacher_inference_yet':True}
(r/'asset_manifest.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
print(json.dumps({'status':'all_verified','bytes':sum(x['bytes'] for x in entries),'files':len(entries)}))
