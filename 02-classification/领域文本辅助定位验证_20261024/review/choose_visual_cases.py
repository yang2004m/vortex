from pathlib import Path
import json,hashlib
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
rs=json.loads((ROOT/"data/eval_labels.json").read_text(encoding="utf-8"))["records"]
status=json.loads((ROOT/"results/pipeline_status.json").read_text(encoding="utf-8"));assert status["generations_started"]==0
chosen=[];groups=set()
for pred,count in [(lambda r:not r["boxes"],1),(lambda r:len(r["boxes"])>1,1),(lambda r:len(r["boxes"])==1,2)]:
 for r in sorted(rs,key=lambda r:r["id"]):
  if pred(r) and r["group_id"] not in groups:
   chosen.append({k:r[k] for k in ["id","filename","group_id","sha256"]});groups.add(r["group_id"]);count-=1
   if count==0:break
v={"scope":"4 visual cases fixed before any heldout generation; one negative, one multi-target, two single-target from distinct dates; SHA-order, no result-based selection","time":datetime.now(timezone.utc).isoformat(),"generations_when_selected":0,"records":chosen}
(ROOT/"review/visual_cases.json").write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"visual_case_ids":[x["id"] for x in chosen]}))
