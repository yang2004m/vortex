import os,sys,time,subprocess,traceback,fcntl,html,tarfile,argparse
from pathlib import Path
from fast_common import ROOT,ORIGINAL,BASE,read,write,utc,verify,selected,original
def stage(command,log):
    with Path(log).open('x',encoding='utf-8') as f:
        p=subprocess.Popen(command,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT);return dict(pid=p.pid,exit_code=p.wait(),utc=utc())
def refs(run,jobs):
    result=[]
    for c in jobs:
        folder=ORIGINAL/'run'/c['job'] if c['job']=='U0_seed26' else run/c['job']
        receipt=folder/'completion_receipt.json'
        if receipt.exists():
            r=read(receipt);assert r['status']=='PASS' and r['counts']['optimizer_updates']==7020
            result.append(dict(job=c['job'],id=c['id'],seed=c['seed'],title=c['title'],folder=str(folder),reused=c['job']=='U0_seed26',counts=r['counts'],seconds=r['seconds'],metrics=read(folder/'metrics.json')))
    return result
def report(run,jobs):
    records=refs(run,jobs);write(run/'review/summary.json',dict(completed=len(records),total=9,records=records))
    table=''.join('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in (r['job'],r['title'],round(r['metrics']['synthetic_validation']['mean_positive_iou'],4),round(r['metrics']['synthetic_test']['mean_positive_iou'],4),round(r['metrics']['real_validation']['classification_accuracy'],4),'已完成旧实现' if r['reused'] else '加速实现'))+'</tr>' for r in records)
    (run/'review/index.html').write_text('<!doctype html><meta charset="utf-8"><title>冻结与解冻核心9次</title><style>body{font:16px sans-serif;margin:40px}td,th{padding:10px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>冻结与解冻核心对照</h1><p>复用已完成U0_seed26；暂停U1不纳入本9次。加速通过BF16容差检查，浮点计算不保证逐位相同。真实定位框人工核查，不计算不完整真实框定位指标。</p><table><tr><th>任务</th><th>配置</th><th>合成验证IoU</th><th>合成测试IoU</th><th>真实验证分类准确率</th><th>实现</th></tr>'+table+'</table>',encoding='utf-8')
    return records
def compact(run,jobs):
    import numpy as np
    out=run/'compact_export';out.mkdir(exist_ok=False);objects=[];patterns=[];models=[]
    for r in refs(run,jobs):
        for phase in ('source','final'):
            folder=Path(r['folder'])/phase;records=read(folder/'predictions.json');obj=[];pat=[]
            for p in records:
                with np.load(folder/'raw'/(p['key']+'.npz'),allow_pickle=False) as a:obj.append(np.uint8(np.clip(a['objectness'],0,1)*255));pat.append(np.uint8(np.clip(a['P'],0,1)*255))
            objects.append(obj);patterns.append(pat);models.append(dict(job=r['job'],id=r['id'],seed=r['seed'],title=r['title'],phase=phase,records=records,reused=r['reused']))
    np.savez_compressed(out/'heatmaps.npz',objectness=np.array(objects),P=np.array(patterns));write(out/'predictions.json',models)
    for src in [run/'review/summary.json',run/'review/index.html',run/'suite_receipt.json',run/'execution_settings.json']:(out/src.name).write_bytes(src.read_bytes())
    write(out/'export_receipt.json',dict(status='PASS',models=9,stages=2,new_forwards=0,new_updates=0,sha256={p.name:original.sha(p) for p in out.iterdir()}))
    with tarfile.open(run/'results_compact.tar.gz','w:gz') as t:
        for p in out.iterdir():t.add(p,arcname=p.name)
    write(run/'results_archive_receipt.json',dict(sha256=original.sha(run/'results_compact.tar.gz'),bytes=(run/'results_compact.tar.gz').stat().st_size))
def main(train=False):
    verify();run=ROOT/'run';jobs=selected()
    if train:
        assert read(ROOT/'optimization_exit.json')['exit_code']==0
        assert read(run/'benchmark_summary.json')['status']=='PASS'
        assert read(run/'plan.json')==jobs
    else:
        run.mkdir(exist_ok=False);write(run/'plan.json',jobs)
    from common import canonical
    pl=(ROOT/'package.lock').open('a+');fcntl.flock(pl,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gl=(Path('/tmp')/('aurora_b_'+canonical(os.environ.get('CUDA_VISIBLE_DEVICES','0'))[:12]+'.lock')).open('a+');fcntl.flock(gl,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from runtime import idle_gpu,environment
    idle_gpu();env=environment();write(run/('training_environment.json' if train else 'optimization_environment.json'),env)
    pause=read(ORIGINAL/'authorized_pause_20261105/worker_paused_receipt.json');assert pause['status']=='PAUSED_BY_USER' and pause['job']=='U1_seed26'
    assert read(ORIGINAL/'coordinator_exit.json')['exit_code']==1
    # No old queue process may remain alive. Original failure receipts are preserved verbatim.
    oldpid=read(ORIGINAL/'launch_receipt.json')['pid']
    if Path('/proc/'+str(oldpid)+'/stat').exists():
        text=Path('/proc/'+str(oldpid)+'/stat').read_text();assert text[text.rfind(')')+2:].split()[0]=='Z'
    assert len(refs(run,jobs))==1 and refs(run,jobs)[0]['job']=='U0_seed26'
    if not train:
        write(run/'scope_receipt.json',dict(total=9,reused=['U0_seed26'],new_jobs=8,new_formal_updates_expected=56160,core_formal_updates_expected=63180,
            paused_excluded_job='U1_seed26',paused_excluded_updates=pause['counts']['optimizer_updates'],old_source_and_results_read_only=True,automatic_retry=False))
        write(run/'live.json',dict(status='CPU_CHECK',utc=utc()))
        cpu=stage([sys.executable,'-B','fast_tests.py'],run/'cpu_check.log');write(run/'cpu_check_exit.json',cpu);assert cpu['exit_code']==0
        settings={};candidates=[];(run/'benchmark').mkdir()
        for mode in ('U0','U3','U6'):
            passed=[]
            for micro,gc in [(8,False),(16,False),(8,True)]:
                name=f'{mode}_micro{micro}_gc{int(gc)}';out=run/'benchmark'/name
                write(run/'live.json',dict(status='ACCELERATION_CHECK',case=name,utc=utc(),formal_updates_new=0))
                result=stage([sys.executable,'-B','benchmark_case.py','--mode',mode,'--micro',str(micro),'--out',str(out)]+(['--checkpoint'] if gc else []),run/(name+'.log'))
                write(run/'benchmark_exits'/(name+'.json'),result);candidates.append(dict(case=name,**result))
                if result['exit_code']==0:
                    r=read(out/'receipt.json');assert r['status']=='PASS';passed.append((1920*r['fast_source']['effective_update_seconds']+5100*r['fast_adapt']['effective_update_seconds'],r))
            assert passed,'No parity/capacity-qualified acceleration candidate for '+mode
            passed.sort(key=lambda x:x[0]);best=passed[0][1]
            assert best['source_speedup']>=1.05,'No measured source speed improvement for '+mode
            settings[mode]={k:best[k] for k in ('micro','checkpoint','source_speedup','projected_full_cache_vram_bytes')}
            settings[mode]['benchmark_receipt']=str(run/'benchmark'/f"{mode}_micro{best['micro']}_gc{int(best['checkpoint'])}"/'receipt.json')
        write(run/'benchmark_summary.json',dict(status='PASS',execution_settings=settings,candidates=candidates,all_fixture_updates_discarded=True,formal_updates=0,
            tolerances_predefined=True,selection_by_speed_and_memory_only=True,models_not_selected_by_accuracy=True))
        write(run/'execution_settings.json',settings);report(run,jobs)
        write(run/'optimization_receipt.json',dict(status='PASS',utc=utc(),execution_settings=settings,new_formal_updates=0,training_still_paused=True))
        write(run/'live.json',dict(status='OPTIMIZED_READY_PAUSED',utc=utc(),new_formal_updates=0))
        return
    settings=read(run/'execution_settings.json');report(run,jobs)
    for c in jobs:
        completed=refs(run,jobs)
        if c['job']=='U0_seed26':continue
        verify();folder=run/c['job'];assert not folder.exists();config=run/'configs'/(c['job']+'.json');write(config,c)
        write(run/'queue_status.json',dict(status='RUNNING',active=c['job'],finished=completed,total=9,utc=utc()))
        with (run/(c['job']+'.log')).open('x',encoding='utf-8') as log:
            p=subprocess.Popen([sys.executable,'-B','fast_worker.py','--job',str(config),'--execution',str(run/'execution_settings.json'),'--out',str(folder),'--run',str(run)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            write(run/'active_submission.json',dict(job=c['job'],pid=p.pid,utc=utc()));code=p.wait()
        write(run/'process_exits'/(c['job']+'.json'),dict(exit_code=code,pid=p.pid,utc=utc()));assert code==0,'Formal worker failed; no automatic retry'
        report(run,jobs)
    records=refs(run,jobs);assert len(records)==9;assert sum(r['counts']['optimizer_updates'] for r in records)==63180
    verify();write(run/'suite_receipt.json',dict(status='PASS',completed=9,reused=1,newly_trained=8,new_formal_updates=56160,core_formal_updates=63180,utc=utc(),statuses=records,automatic_retry=False))
    compact(run,jobs);write(run/'queue_status.json',dict(status='PASS',finished=records,total=9,active=None,utc=utc()));write(run/'live.json',dict(status='PASS',utc=utc()))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');args=p.parse_args();rc=0
    try:main(args.train)
    except BaseException:
        rc=1;write(ROOT/'failure.json',dict(utc=utc(),error=traceback.format_exc(),automatic_retry=False));write(ROOT/'run/live.json',dict(status='FAILED',utc=utc(),error=traceback.format_exc()));traceback.print_exc()
    finally:write(ROOT/('coordinator_exit.json' if args.train else 'optimization_exit.json'),dict(exit_code=rc,pid=os.getpid(),utc=utc()))
    raise SystemExit(rc)
