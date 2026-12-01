"""Tool-managed supervisor, hidden child, durable exit receipt; no duplicate launch."""
from datetime import datetime,timezone,timedelta
import argparse,subprocess
from study import *
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--phase',choices=['screen','confirmation'],default='screen');parser.add_argument('--resume',action='store_true');args=parser.parse_args()
    binding=verify_binding();require_space()
    if (ROOT/'launch.json').exists():
        old=read(ROOT/'launch.json')
        from snapshots.runtime import process_identity
        if process_identity(old['child_pid']) is not None:raise RuntimeError('Prior child still active; duplicate refused')
        receipt=ROOT/f"results/{old['phase']}/launcher_exit_{old['child_pid']}.json"
        if not receipt.exists():raise RuntimeError('Prior exit must be confirmed and recorded, sandbox absence insufficient')
        if args.phase==old['phase'] and not args.resume:raise RuntimeError('Same-phase relaunch requires audited identical-config --resume')
        if (ROOT/f'results/{args.phase}/summary.json').exists():raise RuntimeError('Phase already computed; relaunch refused')
        immutable(ROOT/'results/launch_history'/f"{old['child_pid']}.json",old)
    stamp=datetime.now(timezone.utc).astimezone(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    stdout=ROOT/'results'/f'pipeline_{args.phase}_{stamp}_stdout.log';stderr=ROOT/'results'/f'pipeline_{args.phase}_{stamp}_stderr.log'
    command=[sys.executable,'-B','-u',str(ROOT/'code/run_study.py'),'--phase',args.phase]
    with stdout.open('xb') as out,stderr.open('xb') as err:
        p=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        launch=dict(launch_utc=utc_now(),phase=args.phase,child_pid=p.pid,supervisor_pid=os.getpid(),command=command,stdout=str(stdout),stderr=str(stderr),
            binding_sha256=binding,resume=args.resume,tool_supervised=True,visible_interactive_window=False)
        atomic_json(ROOT/'launch.json',launch);print(json.dumps(launch,ensure_ascii=False),flush=True);result=p.wait()
    atomic_json(ROOT/f'results/{args.phase}/launcher_exit_{p.pid}.json',dict(**launch,exit_code=result,exited_utc=utc_now()))
    print(json.dumps(dict(child_pid=p.pid,exit_code=result,exited_utc=utc_now())),flush=True);raise SystemExit(result)
