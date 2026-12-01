"""Read append-only journals only; no checkpoint or atomic training-state polling."""
from pathlib import Path
import json
from common import ROOT,read
if not (ROOT/'latest_run.json').exists():print('NOT STARTED');raise SystemExit()
run=Path(read(ROOT/'latest_run.json')['path']);out={'run':str(run)}
for arm in ['baseline','C_mask']:
    p=run/arm/'journal.jsonl'
    if p.exists():
        for s in reversed(p.read_text(encoding='utf-8').splitlines()):
            try:out[arm]=json.loads(s);break
            except json.JSONDecodeError:continue
if (run/'supervisor_exit.json').exists():out['supervisor_exit']=read(run/'supervisor_exit.json')
print(json.dumps(out,ensure_ascii=False,indent=2))
