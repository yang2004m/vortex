import datetime,hashlib,json,os,shlex,warnings
from pathlib import Path,PurePosixPath
import numpy as np
warnings.filterwarnings('ignore');import paramiko
R=Path(__file__).resolve().parent
assert not (R/'cancel_shutdown.flag').exists(),'Shutdown cancelled by user steering'
for marker in ['all_shards_downloaded.done','finalization.done','metadata_downloaded.done']:assert (R/marker).exists(),marker
v=json.loads((R/'local_verification.json').read_text());qa=json.loads((R/'qa_verified.json').read_text());contract=json.loads((R/'task_contract.json').read_text());assert contract['shutdown_after_verified_local_backup'] and v['all_shard_hashes_match'] and v['source_images_unchanged'] and qa['passed'];assert v['images']==5475 and v['shards']==172
features=np.load(R/'full_image_features.npy',mmap_mode='r',allow_pickle=False);assert features.shape==(5475,2048) and np.isfinite(features).all()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    return h.hexdigest()
metadata=json.loads((R/'remote_metadata/files_manifest.json').read_text())
for row in metadata:assert sha(R/'remote_metadata'/row['file'])==row['sha256']
v['derived_file_sha256']={name:sha(R/name) for name in ['full_image_features.npy','predictions.json','features_index.json','report.html']};v['metadata_files_verified']=len(metadata);(R/'local_verification.json').write_text(json.dumps(v,indent=2),encoding='utf-8')
c=paramiko.SSHClient();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('connect.westc.seetacloud.com',port=33881,username='root',password=os.environ['QWEN_SSH_PASSWORD'],timeout=20)
_,o,e=c.exec_command('ps -eo pid,comm,args');lines=o.read().decode().splitlines();o.close();e.close();pids=[]
for line in lines[1:]:
    parts=line.strip().split(None,2)
    if len(parts)!=3:continue
    pid,comm,cmd=parts
    try:words=shlex.split(cmd)
    except ValueError:continue
    if comm=='supervisord' or any(PurePosixPath(w).name=='supervisord' for w in words[:3]):pids.append(int(pid))
assert len(pids)==1,pids
receipt={'verified_local_images':5475,'verified_shards':172,'all_features_and_predictions_downloaded':True,'report_QA_passed':True,'requested_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'platform_action':'Terminate provider supervisord, matching installed shutdown mechanism; no Trash cleanup','supervisord_pid':pids[0]}
(R/'shutdown_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
_,o,e=c.exec_command(f"nohup /bin/sh -c 'sleep 2; kill -TERM {pids[0]}' >/dev/null 2>&1 </dev/null & echo SHUTDOWN_SCHEDULED");response=o.read().decode().strip();o.close();e.close();c.close();assert response=='SHUTDOWN_SCHEDULED';receipt['command_accepted']=True;(R/'shutdown_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8');print('SHUTDOWN_SCHEDULED',pids[0],flush=True)
