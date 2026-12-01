import concurrent.futures,hashlib,math,os,time,warnings
from pathlib import Path
warnings.filterwarnings('ignore');import paramiko
R=Path(__file__).resolve().parent;src=R/'images.tar';remote='/root/autodl-tmp/qwen/aurora_tscam_inference_20261119';size=src.stat().st_size;chunk=32*1024**2
def connect():
    c=paramiko.SSHClient();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('connect.westc.seetacloud.com',port=33881,username='root',password=os.environ['QWEN_SSH_PASSWORD'],timeout=25);return c
def send(i):
    n=min(chunk,size-i*chunk);dest=f'{remote}/images.part.{i:03d}'
    for attempt in range(6):
        c=None
        try:
            c=connect();s=c.open_sftp()
            try:
                if s.stat(dest).st_size==n:s.close();c.close();return
            except IOError:pass
            with src.open('rb') as inp,s.open(dest,'wb') as out:
                inp.seek(i*chunk);out.set_pipelined(True);remaining=n
                while remaining:
                    b=inp.read(min(1024**2,remaining));out.write(b);remaining-=len(b)
            assert s.stat(dest).st_size==n;s.close();c.close();print('UPLOADED',i+1,math.ceil(size/chunk),flush=True);return
        except Exception:
            if c:c.close()
            if attempt==5:raise
            time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(send,range(math.ceil(size/chunk))))
sha=hashlib.sha256(src.read_bytes()).hexdigest();c=connect();_,o,e=c.exec_command(f'cd {remote} && cat images.part.* > images.tar && sha256sum images.tar');v=o.read().decode();assert sha in v;print('UPLOAD_SHA256_VERIFIED',sha,flush=True);o.close();e.close();c.close();(R/'upload.done').touch()
