import concurrent.futures,hashlib,json,math,os,time,warnings
from pathlib import Path
warnings.filterwarnings('ignore')
import paramiko
ROOT=Path(__file__).resolve().parent
src=ROOT/'history_inputs.tar.gz';size=src.stat().st_size;chunk=64*1024**2
remote='/root/autodl-tmp/qwen/scheme_comparison_20261118'
def connect():
    c=paramiko.SSHClient();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('connect.westc.seetacloud.com',port=33881,username='root',password=os.environ['QWEN_SSH_PASSWORD'],timeout=30);return c
def part(i):
    start=i*chunk;n=min(chunk,size-start);dest=f'{remote}/history.part.{i:03d}'
    for attempt in range(6):
        c=None
        try:
            c=connect();s=c.open_sftp()
            try:
                if s.stat(dest).st_size==n:s.close();c.close();return i
            except IOError:pass
            with src.open('rb') as f,s.open(dest,'wb') as out:
                f.seek(start);out.set_pipelined(True);left=n
                while left:
                    b=f.read(min(1024*1024,left));out.write(b);left-=len(b)
            assert s.stat(dest).st_size==n;s.close();c.close();print('UPLOADED',i+1,math.ceil(size/chunk),flush=True);return i
        except Exception as e:
            if c:c.close()
            if attempt==5:raise
            print('RETRY',i,type(e).__name__,flush=True);time.sleep(2)
with concurrent.futures.ThreadPoolExecutor(8) as pool:list(pool.map(part,range(math.ceil(size/chunk))))
sha=hashlib.sha256(src.read_bytes()).hexdigest()
c=connect();cmd=f'cd {remote} && cat history.part.* > history_inputs.tar.gz && sha256sum history_inputs.tar.gz'
_,out,err=c.exec_command(cmd);result=out.read().decode();assert sha in result,result
out.close();err.close();c.close();print('ARCHIVE_VERIFIED',sha,flush=True)
(ROOT/'upload.done').touch()
