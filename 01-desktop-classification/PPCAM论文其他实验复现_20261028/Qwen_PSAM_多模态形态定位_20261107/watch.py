import argparse,time
from mm.pipeline import status
p=argparse.ArgumentParser();p.add_argument('--run');p.add_argument('--interval',type=float,default=10);a=p.parse_args()
while True:
    try:
        r=status(a.run)
        if r['status'] in ['COMPLETE','FAILED','PAUSED']:break
    except FileNotFoundError:print('Waiting for the first run to create status...',flush=True)
    time.sleep(max(2,a.interval))
