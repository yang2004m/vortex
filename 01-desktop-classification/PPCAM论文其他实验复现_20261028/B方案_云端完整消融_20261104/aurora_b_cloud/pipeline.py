import argparse,os,sys,time,subprocess,traceback,shutil
from pathlib import Path
from common import ROOT,read,write,append,sha,utc,canonical
from experiments import plan

def verify_code():
    seal=read(ROOT/'package_code_manifest.json')
    for relative,expected in seal.items():assert sha(ROOT/relative)==expected,'Changed package code/config: '+relative
    return canonical(seal)

def verify_assets():
    receipt=read(ROOT/'data/assets_receipt.json');assert receipt['status']=='PASS'
    for relative,r in receipt['files'].items():assert sha(ROOT/relative)==r['sha256'],'Changed asset: '+relative
    return sha(ROOT/'data/assets_receipt.json')

def subprocess_stage(command,log,timeout=None):
    with Path(log).open('w',encoding='utf-8') as f:
        p=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT)
        try:code=p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            p.terminate()
            try:code=p.wait(timeout=45)
            except subprocess.TimeoutExpired:p.kill();code=p.wait()
            return dict(exit_code=code,timeout=True,pid=p.pid)
    return dict(exit_code=code,timeout=False,pid=p.pid)

def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',choices=['overnight','full','core'],default='overnight')
    p.add_argument('--hours',type=float,default=8);p.add_argument('--per-job-hours',type=float,default=1)
    p.add_argument('--seeds',type=int,nargs='+',default=[26,27,28]);p.add_argument('--cache-device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--continue-run',type=Path);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    assert a.hours>0 and a.per_job_hours>0 and len(a.seeds)==len(set(a.seeds))
    code_sha=verify_code();assets_sha=verify_assets()
    if a.check_only:
        result=subprocess_stage([sys.executable,'-B','selftest.py','--output',str(ROOT/'runtime/cpu_selftest.json')],ROOT/'runtime/cpu_selftest.log',600)
        assert result['exit_code']==0,result;print('CPU CHECK PASS; no formal train and no encoder forward');return
    assert os.name=='posix','Formal cloud run requires Linux'
    import fcntl
    lock=Path('/tmp')/('aurora_b_'+canonical(os.environ.get('CUDA_VISIBLE_DEVICES','0'))[:12]+'.lock')
    with lock.open('w') as lf:
        fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
        from runtime import idle_gpu
        idle_gpu()
        if a.continue_run:
            run=a.continue_run.resolve();assert run.parent==(ROOT/'runs').resolve()
            anchor=read(run/'run.json');assert anchor['code_sha']==code_sha and anchor['assets_sha']==assets_sha
            jobs=read(run/'plan.json');assert time.time()<anchor['deadline'],'Original suite budget expired; no implicit reset'
        else:
            run=ROOT/'runs'/time.strftime('%Y%m%d_%H%M%S');run.mkdir(parents=True,exist_ok=False)
            launched=float(os.environ.get('AURORA_START_EPOCH',time.time()));jobs=plan(a.suite,tuple(a.seeds))
            anchor=dict(utc=utc(),started_epoch=launched,deadline=launched+a.hours*3600,suite=a.suite,seeds=a.seeds,
                        code_sha=code_sha,assets_sha=assets_sha,automatic_retry=False,automatic_resume=False,
                        max_output_gib=60,per_job_hours=a.per_job_hours,cache_device=a.cache_device)
            write(run/'run.json',anchor);write(run/'plan.json',jobs)
            for job in jobs:write(run/'configs'/(job['job']+'.json'),job)
        write(ROOT/'latest_run.json',dict(run=str(run.relative_to(ROOT)),utc=utc()))
        print('RUN:',run,'jobs=',len(jobs),'budget-hours=',a.hours,flush=True)
        try:
            for stage,cmd in [
                ('cpu_check',[sys.executable,'-B','selftest.py','--output',str(run/'cpu_selftest.json')]),
                ('target_cache',[sys.executable,'-B','-c','from runtime import prepare_features; prepare_features()']),
                ('gpu_check',[sys.executable,'-B','selftest.py','--device','cuda','--output',str(run/'gpu_selftest.json')])]:
                done=run/(stage+'_exit.json')
                if done.exists():assert read(done)['exit_code']==0;continue
                remaining=anchor['deadline']-time.time();assert remaining>60,'Budget expired before preflight'
                result=subprocess_stage(cmd,run/(stage+'.log'),min(900,remaining));write(done,result)
                if result['exit_code']!=0:raise RuntimeError(stage+' failed; inspect '+str(run/(stage+'.log')))
            statuses=[]
            for number,job in enumerate(jobs,1):
                folder=run/job['job'];exitfile=run/'process_exits'/(job['job']+'.json')
                if exitfile.exists():
                    old=read(exitfile)
                    if old['exit_code']==0:assert read(folder/'completion_receipt.json')['status']=='PASS'
                    statuses.append(dict(job=job['job'],status='PASS' if old['exit_code']==0 else 'FAILED_PREVIOUS'));continue
                if folder.exists():
                    statuses.append(dict(job=job['job'],status='UNRESOLVED_PREVIOUS_ATTEMPT'));continue
                if anchor['deadline']-time.time()<60:
                    statuses.append(dict(job=job['job'],status='PENDING_BUDGET'));continue
                if shutil.disk_usage(run).free<20*1024**3:raise RuntimeError('Free disk <20GiB')
                if sum(q.stat().st_size for q in run.rglob('*') if q.is_file())>60*1024**3:raise RuntimeError('Suite output exceeded60GiB')
                verify_code();idle_gpu()
                print(f'[{number}/{len(jobs)}] START {job["job"]}',flush=True)
                cmd=[sys.executable,'-B','worker.py','--job',str(run/'configs'/(job['job']+'.json')),'--out',str(folder),
                     '--deadline',str(anchor['deadline']),'--cache-device',anchor['cache_device'],
                     '--max-job-seconds',str(anchor['per_job_hours']*3600)]
                start=time.time();result=subprocess_stage(cmd,run/(job['job']+'.log'),min(anchor['per_job_hours']*3600+60,max(1,anchor['deadline']-time.time()+45)))
                result.update(utc=utc(),seconds=time.time()-start);write(exitfile,result)
                good=result['exit_code']==0 and (folder/'completion_receipt.json').exists()
                if good:assert read(folder/'completion_receipt.json')['status']=='PASS' and not read(folder/'completion_receipt.json').get('fixture_only',False)
                statuses.append(dict(job=job['job'],status='PASS' if good else 'FAILED',seconds=result['seconds']))
                write(run/'queue_status.json',dict(utc=utc(),finished=statuses,total=len(jobs)))
                subprocess.run([sys.executable,'-B','report.py','--run',str(run)],cwd=ROOT,check=True)
                print(f'[{number}/{len(jobs)}] '+statuses[-1]['status']+' '+job['job'],flush=True)
            verify_code();write(run/'queue_status.json',dict(utc=utc(),finished=statuses,total=len(jobs)))
            subprocess.run([sys.executable,'-B','report.py','--run',str(run)],cwd=ROOT,check=True)
            success=sum(s['status']=='PASS' for s in statuses);complete=success==len(jobs)
            write(run/'suite_receipt.json',dict(status='PASS' if complete else 'INCOMPLETE',utc=utc(),completed=success,total=len(jobs),
                  statuses=statuses,automatic_retry=False,budget_reset=False,real_localization_metrics_computed=False))
            print('RESULT:',run/'review/index.html',f'completed {success}/{len(jobs)}',flush=True)
            if not complete:sys.exit(2)
        except BaseException:
            write(run/'pipeline_failure.json',dict(utc=utc(),traceback=traceback.format_exc(),automatic_retry=False));raise

if __name__=='__main__':
    (ROOT/'runtime').mkdir(exist_ok=True)
    main()
