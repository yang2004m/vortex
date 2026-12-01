from pathlib import Path
import hashlib,json,os,sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(4*1024*1024),b""):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
P=read(ROOT/"protocol.json");pre=read(ROOT/"review/preflight.json");assert pre["state"]=="PASS"
assert pre["common_sha256"]==sha(ROOT/"code/common.py") and pre["protocol_sha256"]==sha(ROOT/"protocol.json") and pre["prompts_sha256"]==sha(ROOT/"data/prompts.json")
assert not (ROOT/"binding.json").exists()
files=[]
for folder in ("code","data","deps"):
 for p in sorted((ROOT/folder).rglob("*")):
  if p.is_file():files.append({"path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size,"sha256":sha(p),"role":"frozen_training_input"})
for p in sorted(ROOT.glob("*.py")):files.append({"path":p.relative_to(ROOT).as_posix(),"bytes":p.stat().st_size,"sha256":sha(p),"role":"setup_source"})
for n in ("protocol.json","review/setup_receipt.json","review/preflight.json"):
 p=ROOT/n;files.append({"path":n,"bytes":p.stat().st_size,"sha256":sha(p),"role":"protocol_or_acceptance"})
asset_manifest=Path(P["source_smoke_root"])/"asset_manifest.json"
for f in read(asset_manifest)["entries"]:
 p=Path(P["model_path"])/f["name"];files.append({"path":str(p),"bytes":f["bytes"],"sha256":f["sha256"],"role":"model_asset"})
files.append({"path":str(asset_manifest),"bytes":asset_manifest.stat().st_size,"sha256":sha(asset_manifest),"role":"model_asset_manifest"})
b={"schema":1,"state":"frozen_before_formal_training","created_utc":datetime.now(timezone.utc).isoformat(),"files":files,"formal_optimizer_updates_max":360,"heldout_generation_max":138,"no_training_on_evaluation_dates":True,"preflight_artificial_updates":3,"preflight_artificial_generations":1}
(ROOT/"binding.json").write_text(json.dumps(b,ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps({"binding_sha256":sha(ROOT/"binding.json"),"bound_files":len(files),"train_images":275,"eval_images":46,"actual_real_updates":0,"preflight_peak_MiB":pre["peak_reserved_MiB"]}))
