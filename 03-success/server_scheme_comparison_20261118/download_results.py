import argparse,concurrent.futures,hashlib,json,math,os,time,warnings
from pathlib import Path
warnings.filterwarnings('ignore')
import paramiko
parser=argparse.ArgumentParser();parser.add_argument('--archive',default='all_results.tar.gz');parser.add_argument('--metadata',default='archive_verification.json');parser.add_argument('--chunk-mb',type=int,default=32);args=parser.parse_args()
ROOT=Path(__file__).resolve().parent;remote='/root/autodl-tmp/qwen/scheme_comparison_20261118';info=json.loads((ROOT/args.metadata).read_text());size=info['archive_bytes'];chunk=args.chunk_mb*1024**2
parts=ROOT/(args.archive.replace('.tar.gz','')+'_download_parts' if args.archive!='all_results.tar.gz' else 'download_parts');parts.mkdir(exist_ok=True)
def connect():
    c=paramiko.SSHClient();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('connect.westc.seetacloud.com',port=33881,username='root',password=os.environ['QWEN_SSH_PASSWORD'],timeout=25);return c
def fetch(i):
    start=i*chunk;n=min(chunk,size-start);dest=parts/f'part.{i:03d}'
    if dest.exists() and dest.stat().st_size==n:return
    for attempt in range(6):
        c=None
        try:
            c=connect();s=paramiko.SFTPClient.from_transport(c.get_transport(),window_size=16*1024**2,max_packet_size=256*1024)
            with s.open(remote+'/'+args.archive,'rb') as f,dest.open('wb') as out:
                f.seek(start);remaining=n
                while remaining:
                    data=f.read(min(1024*1024,remaining))
                    if not data:raise IOError('short read')
                    out.write(data);remaining-=len(data)
            s.close();c.close();assert dest.stat().st_size==n;print('FETCHED',i+1,math.ceil(size/chunk),flush=True);return
        except Exception as e:
            if c:c.close()
            if attempt==5:raise
            print('RETRY',i,type(e).__name__,flush=True);time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(fetch,range(math.ceil(size/chunk))))
dest=ROOT/args.archive;h=hashlib.sha256()
with dest.open('wb') as out:
    for i in range(math.ceil(size/chunk)):
        with (parts/f'part.{i:03d}').open('rb') as f:
            while data:=f.read(8*1024**2):out.write(data);h.update(data)
assert h.hexdigest()==info['archive_sha256'],h.hexdigest()
print('ARCHIVE_SHA256_VERIFIED',h.hexdigest(),flush=True)
(ROOT/(args.archive.replace('.tar.gz','')+'_download.done' if args.archive!='all_results.tar.gz' else 'download.done')).touch()
