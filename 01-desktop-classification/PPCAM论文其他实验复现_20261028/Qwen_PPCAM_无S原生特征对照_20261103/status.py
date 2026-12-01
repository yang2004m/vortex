import json
from pathlib import Path
from common import ROOT,read
if not (ROOT/'latest_run.json').exists():print('NOT STARTED');raise SystemExit()
run=Path(read(ROOT/'latest_run.json')['path']);out={'run':str(run)}
for a in ['direct','residual_psam']:
    p=run/a/'journal.jsonl'
    if p.exists():
        for line in reversed(p.read_text(encoding='utf-8').splitlines()):
            try:out[a]=json.loads(line);break
            except json.JSONDecodeError:pass
if (run/'supervisor_exit.json').exists():out['supervisor_exit']=read(run/'supervisor_exit.json')
print(json.dumps(out,ensure_ascii=False,indent=2))
