import concurrent.futures,datetime,hashlib,json,os,re,time,warnings
from pathlib import Path
warnings.filterwarnings('ignore');import paramiko
import numpy as np
R=Path(__file__).resolve().parent;REMOTE='/root/autodl-tmp/qwen/aurora_tscam_inference_20261119';manifest=json.loads((R/'manifest.json').read_text(encoding='utf-8'));total=manifest['count'];expected=(total+31)//32
for d in ['features','predictions','receipts']:(R/d).mkdir(exist_ok=True)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()
def connect():
    c=paramiko.SSHClient();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('connect.westc.seetacloud.com',port=33881,username='root',password=os.environ['QWEN_SSH_PASSWORD'],timeout=20);return c
def fetch(meta):
    name=meta['name'];assert name==f'shard_{meta["shard"]:04d}'
    assert meta['feature_path']==f'features/{name}.npz' and meta['prediction_path']==f'predictions/{name}.json'
    for attempt in range(7):
        c=None
        try:
            c=connect();s=paramiko.SFTPClient.from_transport(c.get_transport(),window_size=16*1024**2,max_packet_size=256*1024)
            for kind in ['feature','prediction']:
                p=R/meta[kind+'_path'];tmp=p.with_name(p.name+'.part')
                if not (p.exists() and p.stat().st_size==meta[kind+'_bytes'] and sha(p)==meta[kind+'_sha256']):
                    s.get(REMOTE+'/'+meta[kind+'_path'],str(tmp));assert tmp.stat().st_size==meta[kind+'_bytes'];assert sha(tmp)==meta[kind+'_sha256'];tmp.replace(p)
            with np.load(R/meta['feature_path'],allow_pickle=False) as z:
                assert z['full_image_features'].shape==(meta['images'],2048)
                assert z['candidate_features'].shape==(meta['candidate_count'],2048)
                assert z['image_indices'].tolist()==meta['image_indices']
                assert set(np.unique(z['candidate_image_index'])).issubset(set(meta['image_indices']))
                for key in ['full_image_features','candidate_features']:
                    a=z[key];assert np.isfinite(a).all()
                    if len(a):assert np.max(np.abs(np.linalg.norm(a,axis=1)-1))<1e-5
                assert z['msp_scores_by_fold'].shape==z['d8_scores_by_fold'].shape==(meta['candidate_count'],5)
            rows=json.loads((R/meta['prediction_path']).read_text(encoding='utf-8'));assert [r['index'] for r in rows]==meta['image_indices']
            receipt=dict(meta,local_verified=True,verified_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
            path=R/'receipts'/f'{name}.json';tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(receipt,indent=2),encoding='utf-8');tmp.replace(path)
            # Delete only this generated remote feature shard after its complete local copy is verified.
            with s.open(REMOTE+f'/acks/{name}.json','w') as f:f.write(json.dumps({'local_verified':True,'feature_sha256':meta['feature_sha256']}))
            try:s.remove(REMOTE+'/'+meta['feature_path'])
            except IOError:pass
            s.close();c.close();return receipt
        except Exception as e:
            if c:c.close()
            if attempt==6:raise
            print('SYNC_RETRY',name,type(e).__name__,flush=True);time.sleep(3)
done={p.stem:json.loads(p.read_text()) for p in (R/'receipts').glob('shard_*.json')};pending={};last_print=0
with concurrent.futures.ThreadPoolExecutor(4) as pool:
    while True:
        try:
            c=connect();s=c.open_sftp()
            try:names=s.listdir(REMOTE+'/completed')
            except IOError:names=[]
            for filename in sorted(names):
                if not re.fullmatch(r'shard_\d{4}\.json',filename):continue
                name=filename[:-5]
                if name in done or name in pending:continue
                with s.open(REMOTE+'/completed/'+filename) as f:meta=json.loads(f.read().decode('utf-8'))
                pending[name]=pool.submit(fetch,meta)
            for name,future in list(pending.items()):
                if future.done():done[name]=future.result();del pending[name];print('LOCALLY_VERIFIED',len(done),expected,name,flush=True)
            for filename in ['inference_config.json','scorer_validation.json','progress.json']:
                try:s.get(REMOTE+'/'+filename,str(R/filename))
                except IOError:pass
            try:s.stat(REMOTE+'/inference.done');finished=True
            except IOError:finished=False
            if time.time()-last_print>40:
                progress=json.loads((R/'progress.json').read_text()) if (R/'progress.json').exists() else {}
                status={'inferred_images':progress.get('completed_images',0),'total_images':total,'locally_verified_images':sum(x['images'] for x in done.values()),'locally_verified_shards':len(done),'expected_shards':expected,'pending_transfers':len(pending),'feature_bytes_local':sum(x['feature_bytes'] for x in done.values())}
                (R/'sync_progress.json').write_text(json.dumps(status,indent=2));print('STATUS',json.dumps(status),flush=True);last_print=time.time()
            if finished and len(done)==expected:
                s.get(REMOTE+'/infer.log',str(R/'infer.log'));s.close();c.close();break
            s.close();c.close()
        except Exception as e:
            print('MONITOR_RETRY',type(e).__name__,str(e)[:120],flush=True)
            if pending and all(f.done() for f in pending.values()):
                for f in pending.values():f.result()
        time.sleep(10)
assert sum(r['images'] for r in done.values())==total
(R/'all_shards_downloaded.done').touch();print('ALL_RESULTS_DOWNLOADED_AND_VERIFIED',total,len(done),flush=True)
