from pathlib import Path
import json
r=Path(__file__).resolve().parent.parent
p=r/'results/generation_journal.jsonl';rows=[]
if p.exists():
 for line in p.read_text(encoding='utf-8').splitlines():
  try:rows.append(json.loads(line))
  except json.JSONDecodeError:pass
out={'started':sum(x['event']=='started' for x in rows),'completed':sum(x['event']=='completed' for x in rows),'reused':sum(x['event']=='reused' for x in rows),'new_budget':323,'prediction_total':368}
for n in ('process.json','results/supervisor_exit.json','results/terminal.json','results/audit_exit.json','review/numeric_audit.json','review/completion_receipt.json'):
 p=r/n
 if p.exists():out[n]=json.loads(p.read_text(encoding='utf-8-sig'))
out['failures']=[str(p.name) for p in (r/'results').glob('failure_*.json')]
if rows:out['last_event']=rows[-1]
print(json.dumps(out,ensure_ascii=True,indent=2))
