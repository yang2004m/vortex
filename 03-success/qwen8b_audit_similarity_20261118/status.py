import json
from pathlib import Path
p=Path(__file__).resolve().parent
if (p/'progress.json').exists():
    d=json.loads((p/'progress.json').read_text());d.pop('last_ids',None);print(json.dumps(d))
for name in ['generation.done','comparison.done','all.done']:
    print(name,(p/name).exists())
if (p/'compare.log').exists():
    lines=(p/'compare.log').read_text(errors='replace').splitlines();print('COMPARE',lines[-1] if lines else '(starting)')
