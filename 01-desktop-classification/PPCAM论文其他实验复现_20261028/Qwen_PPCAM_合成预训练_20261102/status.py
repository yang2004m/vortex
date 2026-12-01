"""CPU-only status from append-only journals; does not read training checkpoint/state."""
from pathlib import Path
import json
from common import ROOT,read
def tail(p):
    if not p.exists():return None
    with p.open('rb') as f:
        f.seek(0,2);size=f.tell();f.seek(max(0,size-40000));lines=f.read().splitlines()
    for line in reversed(lines):
        try:return json.loads(line)
        except (ValueError,UnicodeError):continue
    return None
if (ROOT/'latest_run.json').exists():
    run=Path(read(ROOT/'latest_run.json')['run']);print(json.dumps({'run':str(run),'supervisor':tail(run/'journal.jsonl'),
        'encoder':tail(run/'cache_journal.jsonl'),'arms':{a:tail(run/a/'journal.jsonl') for a in ['B','H','S','SP']}},ensure_ascii=False,indent=2))
else:print('No formal run yet')
