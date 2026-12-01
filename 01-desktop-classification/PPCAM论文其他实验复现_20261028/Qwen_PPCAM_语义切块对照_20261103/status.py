"""Read append-only journals and terminal exits; never open checkpoints."""
import json
from common import ROOT,read
if not (ROOT/'latest_run.json').exists():
    print(json.dumps({'status':'NOT_STARTED','new_gpu_forward_images':0,'new_updates':0}));raise SystemExit()
from pathlib import Path
r=Path(read(ROOT/'latest_run.json')['path']);out={'run':str(r)}
for arm in ['baseline','crop_only','crop_aligned']:
    p=r/arm/'journal.jsonl'
    if p.exists():
        lines=p.read_text(encoding='utf-8').splitlines();events=[]
        for s in lines:
            try:events.append(json.loads(s))
            except json.JSONDecodeError:pass
        if events:out[arm]=events[-1]
p=r/'encoder_journal.jsonl'
if p.exists():
    for s in reversed(p.read_text(encoding='utf-8').splitlines()):
        try:out['encoder']=json.loads(s);break
        except json.JSONDecodeError:continue
if (r/'supervisor_exit.json').exists():out['supervisor_exit']=read(r/'supervisor_exit.json')
print(json.dumps(out,ensure_ascii=False,indent=2))
