import time,argparse,datetime
from pathlib import Path
from fast_common import ROOT,read
def maybe(p):
    try:return read(p)
    except (FileNotFoundError,ValueError):return {}
def main(follow=False):
    while True:
        run=ROOT/'run';live=maybe(run/'live.json');q=maybe(run/'queue_status.json');summary=maybe(run/'review/summary.json');status=live.get('status','STARTING')
        completed=q.get('finished',summary.get('records',[]));updates=sum(r.get('counts',{}).get('optimizer_updates',0) for r in completed)
        if live.get('job') and live['job'] not in {r['job'] for r in completed}:updates+=live.get('counts',{}).get('optimizer_updates',0)
        stamp=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime('%m-%d %H:%M:%S')
        print(f'[{stamp} China] {status} | completed {len(completed)}/9 | core updates {updates}/63180',flush=True)
        if live.get('case'):print('  Discarded technical candidate:',live['case'],'; formal training remains paused.',flush=True)
        if live.get('job'):print(f"  {live['job']} {live.get('phase')} epoch {live.get('epoch')}/{live.get('epochs')} batch {live.get('batch')}/{live.get('batches')} | vision_active={live.get('vision_active')} | loss={live.get('loss')}\n  GPU allocated {live.get('cuda_allocated_gib',0):.2f}GiB, reserved {live.get('cuda_reserved_gib',0):.2f}GiB | execution {live.get('execution')}",flush=True)
        if status=='OPTIMIZED_READY_PAUSED':print('Optimization PASS. Formal training is still paused. Run the start command when ready.',flush=True);return 3
        if status=='FAILED':print(live.get('error','See remote failure.json'),flush=True);return 1
        if status=='PASS':print('ALL9 PASS. Compact results ready.',flush=True);return 0
        if not follow:return 0
        time.sleep(15)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--follow',action='store_true');a=p.parse_args();raise SystemExit(main(a.follow))
