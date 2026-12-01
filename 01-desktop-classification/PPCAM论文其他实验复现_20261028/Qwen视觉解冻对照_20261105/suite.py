import os,sys,time,subprocess,traceback,shutil,fcntl
from pathlib import Path
from protocol import ROOT,BASE,read,write,utc,rows,code_seal,verify_base

def stage(command,log):
    with Path(log).open('x',encoding='utf-8') as f:
        p=subprocess.Popen(command,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
        return dict(pid=p.pid,exit_code=p.wait(),utc=utc())

def report(run,jobs,finished):
    import html
    summary=[]
    for c in jobs:
        f=run/c['job']/'completion_receipt.json'
        if f.exists():summary.append(dict(job=c['job'],id=c['id'],seed=c['seed'],title=c['title'],completion=read(f),metrics=read(f.parent/'metrics.json')))
    write(run/'review/summary.json',dict(completed=len(summary),total=len(jobs),records=summary))
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in [r['job'],r['title'],round(r['metrics']['synthetic_validation']['mean_positive_iou'],4),
        round(r['metrics']['synthetic_test']['mean_positive_iou'],4),round(r['metrics']['real_validation']['classification_accuracy'],4),round(r['completion']['seconds']/3600,2)])+'</tr>' for r in summary)
    page='<!doctype html><meta charset="utf-8"><title>Qwen视觉解冻27次对照</title><style>body{font:16px sans-serif;max-width:1200px;margin:40px auto}table{border-collapse:collapse;width:100%}td,th{padding:10px;border:1px solid #ddd}</style>'
    page+=f'<h1>Qwen视觉解冻：完成{len(summary)}/27</h1><p>固定最终权重；真实数据只报告分类，不使用不完整真实框计算定位指标。完整逐图预测与原始热图保存在各实验final/source目录。</p><table><tr><th>实验</th><th>配置</th><th>合成验证IoU</th><th>合成测试IoU</th><th>真实验证分类准确率</th><th>小时</th></tr>'+table+'</table>'
    (run/'review/index.html').write_text(page,encoding='utf-8')

def main():
    import torch
    from common import canonical
    run=ROOT/'run';run.mkdir(exist_ok=False);started=time.time();jobs=rows();write(run/'plan.json',jobs)
    write(run/'live.json',dict(status='VERIFYING_INPUTS',utc=utc()))
    code_sha=code_seal();base=verify_base();assert torch.cuda.is_available()
    package_lock=(ROOT/'package.lock').open('a+');fcntl.flock(package_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gpu_lock=(Path('/tmp')/('aurora_b_'+canonical(os.environ.get('CUDA_VISIBLE_DEVICES','0'))[:12]+'.lock')).open('a+')
    fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from runtime import environment,idle_gpu
    idle_gpu();env=environment();assert torch.cuda.is_bf16_supported(),'BF16 not supported'
    write(run/'environment.json',env);write(run/'input_receipt.json',dict(status='PASS',base=base,new_code=code_sha,
        expected_formal_updates=189540,old_task_weights_used=False,wall_clock_deadline=None,automatic_retry=False))
    for name,cmd in [('cpu_check',[sys.executable,'-B','cpu_check.py']),('gpu_check',[sys.executable,'-B','gpu_check.py','--out',str(run/'gpu_check')])]:
        write(run/'live.json',dict(status=name.upper(),utc=utc()))
        r=stage(cmd,run/(name+'.log'));write(run/(name+'_exit.json'),r)
        assert r['exit_code']==0,name+' failed; no formal training submitted'
    assert read(run/'gpu_check/receipt.json')['status']=='PASS'
    finished=[]
    for c in jobs:
        code_seal();out=run/c['job'];config=run/'configs'/(c['job']+'.json');write(config,c)
        write(run/'queue_status.json',dict(status='RUNNING',active=c['job'],finished=finished,total=len(jobs),utc=utc()))
        print(f"START {len(finished)+1}/27 {c['job']}",flush=True)
        with (run/(c['job']+'.log')).open('x',encoding='utf-8') as f:
            p=subprocess.Popen([sys.executable,'-B','train_worker.py','--job',str(config),'--out',str(out),'--run',str(run)],stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
            write(run/'active_submission.json',dict(job=c['job'],pid=p.pid,utc=utc()));exit_code=p.wait()
        write(run/'process_exits'/(c['job']+'.json'),dict(job=c['job'],pid=p.pid,exit_code=exit_code,utc=utc()))
        assert exit_code==0,'Worker failed: '+c['job']
        receipt=read(out/'completion_receipt.json');assert receipt['status']=='PASS' and receipt['counts']['optimizer_updates']==7020
        finished.append(dict(job=c['job'],status='PASS',counts=receipt['counts'],seconds=receipt['seconds']))
        write(run/'queue_status.json',dict(status='RUNNING',active=None,finished=finished,total=len(jobs),utc=utc()));report(run,jobs,finished)
    code_seal();assert verify_base()==base,'Original source/input changed'
    total=sum(x['counts']['optimizer_updates'] for x in finished);assert total==189540
    assert all(x['counts']['encoder_images_started']==x['counts']['encoder_images_completed'] for x in finished)
    write(run/'suite_receipt.json',dict(status='PASS',utc=utc(),completed=27,total=27,formal_optimizer_updates=total,seconds=time.time()-started,
        statuses=finished,automatic_retry=False,original_source_inputs_unchanged=True,real_localization_metrics_computed=False))
    from package_results import package
    package(run)
    write(run/'queue_status.json',dict(status='PASS',active=None,finished=finished,total=27,utc=utc()))
    write(run/'live.json',dict(status='PASS',completed=27,total=27,utc=utc()))
    print('ALL27 PASS; results_compact.tar.gz ready',flush=True)

if __name__=='__main__':
    rc=0
    try:main()
    except BaseException:
        rc=1;write(ROOT/'suite_failure.json',dict(utc=utc(),traceback=traceback.format_exc(),automatic_retry=False))
        if (ROOT/'run').exists():write(ROOT/'run/live.json',dict(status='FAILED',utc=utc(),error=traceback.format_exc()))
        traceback.print_exc()
    finally:write(ROOT/'coordinator_exit.json',dict(exit_code=rc,pid=os.getpid(),utc=utc()))
    sys.exit(rc)
