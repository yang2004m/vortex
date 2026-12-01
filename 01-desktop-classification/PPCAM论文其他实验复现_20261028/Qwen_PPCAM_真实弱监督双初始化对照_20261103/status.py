from pathlib import Path
import json
from common import ROOT,read
if not (ROOT/'latest_run.json').exists():print('NOT STARTED');raise SystemExit()
run=Path(read(ROOT/'latest_run.json')['path']);result={'run':str(run)}
for arm in ['original_init','C_init']:
    p=run/arm/'journal.jsonl'
    if p.exists():
        for line in reversed(p.read_text(encoding='utf-8').splitlines()):
            try:result[arm]=json.loads(line);break
            except json.JSONDecodeError:pass
if (run/'supervisor_exit.json').exists():result['supervisor_exit']=read(run/'supervisor_exit.json')
print(json.dumps(result,ensure_ascii=False,indent=2))
