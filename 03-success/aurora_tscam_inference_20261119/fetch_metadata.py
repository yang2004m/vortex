import argparse,hashlib,json,os,time,warnings
from pathlib import Path
warnings.filterwarnings('ignore');import paramiko
R=Path(__file__).resolve().parent;parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');args=parser.parse_args()
if args.wait:
    while not (R/'all_shards_downloaded.done').exists():time.sleep(15)
D=R/'remote_metadata';D.mkdir(exist_ok=True);c=paramiko.SSHClient();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('connect.westc.seetacloud.com',port=33881,username='root',password=os.environ['QWEN_SSH_PASSWORD'],timeout=25);s=c.open_sftp();base='/root/autodl-tmp/qwen/aurora_tscam_inference_20261119';rows=[]
for name in sorted(s.listdir(base)):
    if Path(name).suffix not in ['.py','.json','.log','.done','.flag']:continue
    try:s.get(base+'/'+name,str(D/name))
    except IOError:continue
    p=D/name;rows.append({'file':name,'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
s.close();c.close();(D/'files_manifest.json').write_text(json.dumps(rows,indent=2),encoding='utf-8');(R/'metadata_downloaded.done').touch();print('METADATA_FETCHED',len(rows),flush=True)
