"""User-invoked terminal viewer only. Does not submit, retry, or stop training."""
import argparse,time,json,os,datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):
    try:return json.loads(Path(p).read_text(encoding='utf-8'))
    except (FileNotFoundError,json.JSONDecodeError):return {}
def tail(p,n=1600):
    try:
        with Path(p).open('rb') as f:f.seek(max(0,Path(p).stat().st_size-n));return f.read().decode('utf-8',errors='replace')
    except FileNotFoundError:return ''
def main(follow):
    last=None
    while True:
        q=read(ROOT/'run/queue_status.json');live=read(ROOT/'run/live.json');exitfile=read(ROOT/'coordinator_exit.json');launch=read(ROOT/'launch_receipt.json')
        done=q.get('finished',[]);counts=live.get('counts',{});stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%m-%d %H:%M:%S')
        completed_updates=sum(x.get('counts',{}).get('optimizer_updates',0) for x in done)
        active=live.get('job')
        if active and active not in {x['job'] for x in done}:completed_updates+=counts.get('optimizer_updates',0)
        status=live.get('status','STARTING');print(f"[{stamp} China] {status} | completed {len(done)}/27 | formal updates {completed_updates}/189540",flush=True)
        if active:print(f"  {active} | {live.get('phase')} epoch {live.get('epoch')}/{live.get('epochs')} batch {live.get('batch')}/{live.get('batches')} | vision_active={live.get('vision_active')} | loss={live.get('loss')}",flush=True)
        if status=='GPU_CHECK':print('  Technical gradient/memory checks only; updates discarded.\n'+tail(ROOT/'run/gpu_check.log',700),flush=True)
        if status=='CPU_CHECK':print(tail(ROOT/'run/cpu_check.log',700),flush=True)
        if done:
            seconds=sum(x['seconds'] for x in done);eta=seconds/len(done)*(27-len(done))/3600
            print(f"  Mean completed-job time {seconds/len(done)/3600:.2f}h; rough remaining {eta:.1f}h (unfreeze depth varies)",flush=True)
        if exitfile:
            print('COORDINATOR_EXIT',exitfile,flush=True)
            if exitfile['exit_code']!=0:print(tail(ROOT/'coordinator.log',5000),flush=True);return 1
            print('RESULTS:',ROOT/'run/review/index.html','\nCOMPACT:',ROOT/'run/results_compact.tar.gz',flush=True);return 0
        if launch and not Path('/proc/'+str(launch['pid'])).exists():
            print('Coordinator process missing without durable exit receipt. No completion inferred and no restart.',flush=True);return 2
        if not follow:return 0
        time.sleep(20)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--follow',action='store_true');a=p.parse_args();raise SystemExit(main(a.follow))
