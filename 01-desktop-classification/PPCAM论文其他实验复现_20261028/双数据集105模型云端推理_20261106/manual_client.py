"""User starts inference interactively; credentials remain only in SSH memory."""
from pathlib import Path
import argparse,datetime,getpass,hashlib,json,os,shlex,sys,time,warnings
warnings.filterwarnings('ignore',category=DeprecationWarning)
warnings.filterwarnings('ignore',module='paramiko.*')
import paramiko
ROOT=Path(__file__).resolve().parent
REMOTE='/root/autodl-tmp/aurora_dual105_inference_20261106'
PYTHON='/root/autodl-tmp/aurora_ablation_20261104/aurora_b_cloud/.venv/bin/python'

def read_remote(sftp,name):
    try:
        with sftp.open(REMOTE+'/'+name,'rb') as f:return json.load(f)
    except FileNotFoundError:return None

def connect():
    password=REDACTED_VALUE('SSH password (hidden, not saved): ')
    client=paramiko.SSHClient();client.load_host_keys(str(ROOT/'deployment/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:client.connect('connect.westc.seetacloud.com',port=25440,username='root',password=password,allow_agent=False,look_for_keys=False,timeout=30,auth_timeout=30,banner_timeout=30)
    finally:del password
    client.get_transport().set_keepalive(20)
    return client

def execute(client,source):
    _,out,err=client.exec_command(PYTHON+" -B - <<'PY'\n"+source+"\nPY",timeout=60)
    result=out.read().decode();error=err.read().decode();code=out.channel.recv_exit_status()
    if code:raise RuntimeError(error or result)
    return json.loads(result)

def submit(client):
    code="""from pathlib import Path
import json,subprocess,sys,datetime,hashlib
r=Path(REMOTE)
read=lambda p:json.loads(p.read_text())
utc=lambda:datetime.datetime.now(datetime.timezone.utc).isoformat()
if (r/'manual_submission.json').exists():
 print(json.dumps(dict(status='ATTACHED_EXISTING',submission=read(r/'manual_submission.json'))))
else:
 gate=read(r/'smoke_v2/completion_receipt.json')
 assert gate['status']=='PASS' and read(r/'smoke_v2/worker_exit.json')['exit_code']==0,'Smoke test not accepted'
 for name,h in gate['code_sha256'].items():assert hashlib.sha256((r/name).read_bytes()).hexdigest()==h,'Code changed after test'
 assert not (r/'run').exists() and not (r/'manual_coordinator_launch_receipt.json').exists(),'Existing run; do not duplicate'
 request=dict(utc=utc(),authorization='User typed START in local terminal',new_optimizer_updates=0)
 with (r/'manual_start_request.json').open('x') as f:json.dump(request,f)
 with (r/'manual_coordinator.stdout.log').open('xb') as out,(r/'manual_coordinator.stderr.log').open('xb') as err:
  p=subprocess.Popen([sys.executable,'-B',str(r/'run_suite.py')],cwd=r,stdin=subprocess.DEVNULL,stdout=out,stderr=err,start_new_session=True,close_fds=True)
 v=dict(pid=p.pid,utc=utc(),images=9634,models=105,predictions=1011570)
 with (r/'manual_submission.json').open('x') as f:json.dump(v,f,indent=2)
 print(json.dumps(dict(status='SUBMITTED',submission=v)))
""".replace('Path(REMOTE)','Path('+repr(REMOTE)+')')
    result=execute(client,code);print(result['status'],result['submission'],flush=True)
    (ROOT/'deployment/manual_submission_local.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

def monitor(client,collect=True):
    print('\n实时状态每10秒刷新；Ctrl+C仅退出查看，不停止服务器任务。\n',flush=True)
    with client.open_sftp() as s:
        while True:
            status=read_remote(s,'run/status.json')
            failure=read_remote(s,'manual_suite_failure.json') or read_remote(s,'run/failure.json')
            exitrec=read_remote(s,'manual_coordinator_exit.json')
            now=datetime.datetime.now().strftime('%m-%d %H:%M:%S')
            if failure:
                print(f'[{now}] FAILED — 历史已保留，未自动重试。\n'+json.dumps(failure,ensure_ascii=False,indent=2),flush=True)
                (ROOT/'deployment/manual_failure_local.json').write_text(json.dumps(failure,ensure_ascii=False,indent=2),encoding='utf-8');return
            if status:
                c=status.get('counts',{});n=c.get('formal_head_images_completed',0);enc=c.get('formal_encoder_images_completed',0)
                print(f"[{now}] {status['event']} | 模型 {c.get('models_completed',0)}/105 | 预测 {n:,}/1,011,570 ({100*n/1011570:.2f}%) | 编码 {enc:,}/96,340 | {status.get('job','')} {status.get('completed','')}/{status.get('total','')} | 优化更新 0",flush=True)
                (ROOT/'deployment/live_status_local.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
            elif exitrec:print(f'[{now}] coordinator exit={exitrec}',flush=True)
            else:
                gate=read_remote(s,'smoke_v2/completion_receipt.json');test=read_remote(s,'smoke_v2/status.json')
                print(f'[{now}] 全量尚未启动 | 小样本检查 '+('PASS' if gate and gate['status']=='PASS' else str(test.get('event') if test else '未完成')),flush=True)
            if exitrec:
                if exitrec['exit_code']!=0:raise RuntimeError('Coordinator nonzero exit; inspect receipts.')
                assert read_remote(s,'suite_completion_receipt.json')['status']=='PASS'
                assert read_remote(s,'formal_process_exit.json')['exit_code']==0
                assert read_remote(s,'results_archive_receipt.json')['status']=='PASS'
                print('全量推理及结果归档完成。',flush=True)
                if collect:
                    from collect_results import collect_results
                    collect_results(client)
                return
            time.sleep(10)

def main():
    print('Event + 黄河站 | 9,634张 × 105模型 = 1,011,570条预测')
    print('核心9模型：原始 Online/FastOnline 的原生BF16视觉路径；任务头FP32。')
    print('历史96模型：保持训练时的FP16冻结特征与FP32任务头，避免改掉已有模型定义。')
    print('本窗口不会自动开启全量推理。输入 START 才提交；STATUS 只查看；Q 退出。')
    acceptance=ROOT/'deployment/test_acceptance.json'
    if acceptance.exists():
        gate=json.loads(acceptance.read_text(encoding='utf-8'))
        print(f"准备状态：{gate['status']} | 测试105/105 | 全量未启动（以远程实时状态为准）")
        print('历史保存结果存在BF16数值差异，已单独留档；通过的是本机原实现与单框解码检查。')
    while True:
        choice=input('\nSTART / STATUS / Q > ').strip().upper()
        if choice=='Q':return
        if choice not in ['START','STATUS']:continue
        client=None
        try:
            client=connect()
            if choice=='START':submit(client)
            monitor(client,collect=choice=='START')
        except KeyboardInterrupt:print('\n已退出查看，远程任务未停止。')
        except Exception as e:print('\n操作失败；未自动重试：'+str(e),flush=True)
        finally:
            if client:client.close()
if __name__=='__main__':main()
