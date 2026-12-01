import datetime,json,os,subprocess,sys,time,warnings
from pathlib import Path
warnings.filterwarnings('ignore');import paramiko
R=Path(__file__).resolve().parent
while not all((R/p).exists() for p in ['finalization.done','metadata_downloaded.done']):time.sleep(15)
safe_env={k:v for k,v in os.environ.items() if k!='QWEN_SSH_PASSWORD'}
for script in ['report.py','qa_report.py']:
    with (R/(script[:-3]+'.log')).open('w',encoding='utf-8') as f:p=subprocess.run([sys.executable,str(R/script)],cwd=R,stdout=f,stderr=subprocess.STDOUT,env=safe_env)
    assert p.returncode==0,script
if (R/'cancel_shutdown.flag').exists():print('SHUTDOWN_CANCELLED',flush=True);raise SystemExit
with (R/'shutdown.log').open('w',encoding='utf-8') as f:p=subprocess.run([sys.executable,str(R/'shutdown_after_verification.py')],cwd=R,stdout=f,stderr=subprocess.STDOUT)
assert p.returncode==0,'Shutdown guard failed'
time.sleep(7);checks=[]
for i in range(3):
    c=paramiko.SSHClient();c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    try:c.connect('connect.westc.seetacloud.com',port=33881,username='root',password=os.environ['QWEN_SSH_PASSWORD'],timeout=5,banner_timeout=5,auth_timeout=5);checks.append({'attempt':i+1,'ssh_reachable':True})
    except Exception as e:checks.append({'attempt':i+1,'ssh_reachable':False,'error_type':type(e).__name__})
    finally:c.close()
    if i<2:time.sleep(3)
p=R/'shutdown_receipt.json';receipt=json.loads(p.read_text());receipt['connectivity_checks']=checks;receipt['ssh_unreachable_after_shutdown']=all(not c['ssh_reachable'] for c in checks);receipt['confirmed_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat();p.write_text(json.dumps(receipt,indent=2),encoding='utf-8')
assert receipt['ssh_unreachable_after_shutdown'],'SSH remains reachable; investigate platform stop'
(R/'completed_and_shutdown.done').touch();print('ALL_COMPLETED_VERIFIED_AND_SHUT_DOWN',flush=True)
