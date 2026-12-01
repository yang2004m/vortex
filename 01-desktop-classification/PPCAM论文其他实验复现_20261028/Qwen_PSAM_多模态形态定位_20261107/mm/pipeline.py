"""Foreground one-command coordinator; no SSH credentials, daemon, retries or hidden queues."""
import argparse,datetime,json,os,sys,time,traceback
from pathlib import Path
from .common import ROOT,read,write,append,utc,sha,resolve_asset_root
from .config import make_jobs
from .runtime import exclusive_gpu,verify_assets,verify_code,subprocess_logged

def run_path(value=None):
    root=(ROOT/'runs').resolve()
    if value:p=Path(value);p=p if p.is_absolute() else root/value
    else:p=Path(read(root/'ACTIVE.json')['path'])
    p=p.resolve();assert p.is_relative_to(root),'Run must be inside this package runs directory.';return p
def status(value=None):
    p=run_path(value);r=read(p/'queue_status.json');live=read(p/'live.json') if (p/'live.json').exists() else None
    china=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%m-%d %H:%M:%S China')
    print(f'[{china}] {r["status"]} | completed {r["completed"]}/{r["total"]} | PASS updates {r.get("completed_updates",0)}/{r["expected_updates"]}')
    if live:print(f'  {live["job"]} | {live["phase"]} epoch {live["epoch"]}/{live["epochs"]} batch {live["batch"]}/{live["batches"]} | active updates {live["optimizer_updates"]}/{live["expected_updates"]} | loss={live["loss"]:.6f} beta={live["beta"]:.4f}')
    print('  '+str(p));return r
def pause(value=None):
    p=run_path(value);r=read(p/'queue_status.json');assert r['status']=='RUNNING','Only an active suite can be paused.'
    write(p/'PAUSE_REQUEST.json',dict(utc=utc(),reason='User requested a safe-boundary pause'));print('Pause requested. Current batch will finish; worker will save an exact next-step checkpoint. Run status to confirm PAUSED.')

def execute(a):
    assets=resolve_asset_root(a.assets_root);ROOT.joinpath('runs').mkdir(exist_ok=True)
    with exclusive_gpu() as gpu:
        print('Verifying sealed code/data; no training has started.',flush=True)
        code_hash=verify_code();asset_hash=verify_assets(assets)
        from .prepare import prepare
        prep=prepare(assets)
        if a.resume:
            run=run_path(a.resume);old=read(run/'queue_status.json');assert old['status']=='PAUSED','Only an explicitly paused suite can resume; failures are never automatically recovered.'
            suite=read(run/'suite.json');binding=read(run/'inputs.json')
            assert binding['code_manifest_sha256']==code_hash and binding['asset_manifest_sha256']==asset_hash and binding['preparation_receipt_sha256']==sha(ROOT/'prepared/preparation_receipt.json')
            assert sha(ROOT/'text_cache/receipt.json')==binding['text_receipt_sha256']
            assert sha(ROOT/'target_cache/receipt.json')==binding['target_receipt_sha256']
            if (run/'PAUSE_REQUEST.json').exists():(run/'PAUSE_REQUEST.json').unlink()
        else:
            name=datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f');run=ROOT/'runs'/name;run.mkdir()
            jobs=make_jobs(a.profile,a.seeds,a.methods);suite=dict(schema='qwen_morphology_suite_v1',jobs=jobs,created_utc=utc(),profile=a.profile,
                expected_updates_per_job=7020,expected_updates=7020*len(jobs),selection='fixed source20/adapt100 final checkpoints; no best-F1 selection',old_task_weights_loaded=False)
            write(run/'suite.json',suite)
            for job in jobs:write(run/'job_specs'/f'{job["id"]}.json',job)
            write(ROOT/'runs/ACTIVE.json',dict(path=str(run),utc=utc()))
        queue=dict(status='RUNNING',completed=0,total=len(suite['jobs']),completed_updates=0,expected_updates=suite['expected_updates'],run=str(run),utc=utc())
        write(run/'queue_status.json',queue);write(run/'coordinator_start.json',dict(pid=os.getpid(),utc=utc(),resume=bool(a.resume),gpu=gpu))
        def check_step(args,name):
            rc=subprocess_logged(args,run/'logs'/f'{name}.log')
            write(run/'process_exits'/f'{name}_{time.time_ns()}.json',dict(utc=utc(),exit_code=rc,args=args))
            if rc:raise RuntimeError(f'{name} exited {rc}; see {run / "logs" / (name+".log")}. No automatic retry.')
        try:
            if not a.resume:
                check_step(['-m','mm.selftest','--output',str(run/'cpu_selftest.json')],'cpu_selftest')
                args=['-m','mm.text','--device','cuda']
                if a.text_model:args+=['--model',a.text_model]
                if a.text_revision:args+=['--revision',a.text_revision]
                if a.offline:args+=['--offline']
                check_step(args,'qwen_text_cache')
                binding=dict(code_manifest_sha256=code_hash,asset_manifest_sha256=asset_hash,preparation_receipt_sha256=sha(ROOT/'prepared/preparation_receipt.json'),
                    text_receipt_sha256=sha(ROOT/'text_cache/receipt.json'),prompts_sha256=sha(ROOT/'prompts.json'),fixture_only=False)
                check_step(['-m','mm.selftest','--gpu-smoke','--assets-root',str(assets),'--output',str(run/'gpu_preflight.json')],'gpu_preflight')
                check_step(['-m','mm.vision','--assets-root',str(assets)],'target_cache')
                binding['target_receipt_sha256']=sha(ROOT/'target_cache/receipt.json');write(run/'inputs.json',binding)
            for job in suite['jobs']:
                folder=run/'jobs'/job['id'];receipt=folder/'training_receipt.json'
                if receipt.exists():
                    r=read(receipt);assert r['status']=='PASS' and not r['fixture_only'] and r['counts']['optimizer_updates']==7020
                    exits=list((run/'process_exits').glob(f'{job["id"]}_*.json'));assert exits and read(sorted(exits)[-1])['exit_code']==0
                    queue['completed']+=1;queue['completed_updates']+=7020;write(run/'queue_status.json',queue);continue
                if (run/'PAUSE_REQUEST.json').exists():
                    queue['status']='PAUSED';write(run/'queue_status.json',queue);return 75
                resume_job=folder.exists()
                if resume_job:assert (folder/'pause_receipt.json').exists() and not (folder/'failure.json').exists()
                args=['-m','mm.train','--job',str(run/'job_specs'/f'{job["id"]}.json'),'--run',str(run),'--assets-root',str(assets),'--cache-device',a.cache_device]
                if resume_job:args+=['--resume']
                rc=subprocess_logged(args,run/'logs'/f'{job["id"]}.log',run)
                write(run/'process_exits'/f'{job["id"]}_{time.time_ns()}.json',dict(utc=utc(),exit_code=rc,job=job['id'],resume=resume_job))
                if rc==75:
                    assert read(folder/'pause_receipt.json')['status']=='PAUSED';queue['status']='PAUSED';write(run/'queue_status.json',queue);return 75
                if rc:raise RuntimeError(f'{job["id"]} exited {rc}; preserving failure, weights, counts and logs. No retry.')
                r=read(receipt);assert r['status']=='PASS' and r['expected_updates']==r['counts']['optimizer_updates']==7020 and r['counts']['attempts_started']==r['counts']['attempts_completed']
                queue['completed']+=1;queue['completed_updates']+=7020;write(run/'queue_status.json',queue)
            assert queue['completed']==queue['total'] and queue['completed_updates']==suite['expected_updates']
            write(run/'training_suite_receipt.json',dict(status='PASS',utc=utc(),jobs=queue['completed'],formal_updates=queue['completed_updates'],workers_exit_zero=True,inputs=binding))
            check_step(['-m','mm.infer','--run',str(run),'--assets-root',str(assets)],'fixed_weight_inference')
            from .report import build
            page=build(run);queue['status']='COMPLETE';write(run/'queue_status.json',queue)
            write(run/'completion_receipt.json',dict(status='PASS',utc=utc(),jobs=queue['completed'],formal_updates=queue['completed_updates'],report=str(page),inputs=binding,
                inference_receipt_sha256=sha(run/'exports/completion_receipt.json'),report_receipt_sha256=sha(run/'report_receipt.json')))
            print(f'COMPLETE: {queue["completed"]} jobs; {queue["completed_updates"]} formal updates. Report: {page}',flush=True);return 0
        except BaseException:
            queue['status']='FAILED';write(run/'queue_status.json',queue)
            write(run/'failure.json',dict(status='FAILED',utc=utc(),traceback=traceback.format_exc(),automatic_retry=False,queue=queue));raise
        finally:
            write(run/('coordinator_exit_'+str(time.time_ns())+'.json'),dict(utc=utc(),status=queue['status'],exit_code=0 if queue['status']=='COMPLETE' else 75 if queue['status']=='PAUSED' else 1))

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='command',required=True)
    run=sub.add_parser('run');run.add_argument('--profile',choices=['core','full'],default='core');run.add_argument('--seeds',type=int,nargs='+',default=[26]);run.add_argument('--methods',nargs='+')
    run.add_argument('--resume');run.add_argument('--assets-root');run.add_argument('--cache-device',choices=['auto','cpu','cuda'],default='auto');run.add_argument('--text-model');run.add_argument('--text-revision');run.add_argument('--offline',action='store_true')
    for name in ['status','pause']:
        s=sub.add_parser(name);s.add_argument('--run')
    a=p.parse_args()
    if a.command=='status':status(a.run);return 0
    if a.command=='pause':pause(a.run);return 0
    return execute(a)

if __name__=='__main__':raise SystemExit(main())
