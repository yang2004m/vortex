import datetime,hashlib,json,os,shlex,time,warnings
from pathlib import Path,PurePosixPath
warnings.filterwarnings('ignore')
import paramiko
R=Path(__file__).resolve().parent
contract=json.loads((R/'task_contract.json').read_text(encoding='utf-8'));v=json.loads((R/'local_verification_final.json').read_text())
assert contract['shutdown_authorized'] is True and v['all_files_match'] is True
assert v['verified_files']==1570 and v['feature_files_verified']==7 and v['image_feature_rows']==2320
assert (R/'feature_catalog.md').is_file() and (R/'comparison_report.html').stat().st_size>100000
assert 'data-qa="passed"' in (R/'qa/rendered.html').read_text(encoding='utf-8')
c=paramiko.SSHClient();c.set_missing_host_key_policy(paramiko.AutoAddPolicy());c.connect('connect.westc.seetacloud.com',port=33881,username='root',password=os.environ['QWEN_SSH_PASSWORD'],timeout=15)
_,out,err=c.exec_command('ps -eo pid,comm,args');lines=out.read().decode().splitlines();out.close();err.close();supervisors=[]
for line in lines[1:]:
    parts=line.strip().split(None,2)
    if len(parts)!=3:continue
    pid,comm,args=parts
    try:words=shlex.split(args)
    except ValueError:continue
    if comm=='supervisord' or any(PurePosixPath(w).name=='supervisord' for w in words[:3]):supervisors.append(int(pid))
assert len(supervisors)==1,supervisors
pid=supervisors[0]
receipt={'requested_action':'shutdown after all results and features verified locally','platform_shutdown_mechanism':'Terminate the supervisord process, as in the installed provider shutdown command','supervisord_pid':pid,'provider_command_sha256':hashlib.sha256((R/'shutdown_command_reference.sh').read_bytes()).hexdigest(),'unrelated_trash_cleanup_executed':False,'preconditions_verified':v,'requested_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
(R/'shutdown_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
cmd=f"nohup /bin/sh -c 'sleep 2; kill -TERM {pid}' >/dev/null 2>&1 </dev/null & echo SHUTDOWN_SCHEDULED"
_,out,err=c.exec_command(cmd);answer=out.read().decode().strip();errors=err.read().decode();out.close();err.close();c.close()
assert answer=='SHUTDOWN_SCHEDULED',(answer,errors)
receipt['command_accepted']=True;(R/'shutdown_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(json.dumps({'command_accepted':True,'supervisord_pid':pid,'verified_files':v['verified_files'],'image_feature_rows':2320}),flush=True)
