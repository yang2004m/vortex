"""Current-turn stage continuation after the separately running encoder succeeds."""
import subprocess,sys,time,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
deadline=time.time()+7200
while not (ROOT/'results/encoder.json').exists():
    if time.time()>deadline:raise RuntimeError('Encoder did not complete within continuation deadline')
    time.sleep(5)
assert len(list((ROOT/'cache').glob('*.npz')))==340
for stage in ['train','analyze']:
    with (ROOT/'logs'/f'{stage}.log').open('w',encoding='utf-8') as log:
        result=subprocess.run([sys.executable,'-u','run.py','--stage',stage],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    if result.returncode:raise RuntimeError(f'{stage} failed: inspect logs/{stage}.log')
    print(stage+' completed',flush=True)
print('Expanded experiment computation complete; independent QA still required.',flush=True)
