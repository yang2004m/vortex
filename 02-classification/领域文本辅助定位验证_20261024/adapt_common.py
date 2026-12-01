from pathlib import Path
r=Path(__file__).resolve().parent
p=r/"code/common.py";s=p.read_text(encoding="utf-8-sig")
s+="\n\n"+(Path(r"D:\classification\Qwen单目标复核_20261024\code\common.py").read_text(encoding="utf-8-sig").split("def frozen_value_sha(model):",1)[1].join(["def frozen_value_sha(model):",""]))
s+='''
def select_arm(arm):
 prompts=json.loads((ROOT/"data/prompts.json").read_text(encoding="utf-8"))["prompts"]
 assert arm in P["arms"] and arm in prompts
 P["prompt"]=prompts[arm]
 return hashlib.sha256(P["prompt"].encode("utf-8")).hexdigest()

def verify_binding(full=False):
 b=json.loads((ROOT/"binding.json").read_text(encoding="utf-8"))
 for e in b["files"]:
  q=Path(e["path"]);q=q if q.is_absolute() else ROOT/q
  assert q.stat().st_size==e["bytes"]
  if full or e.get("role")!="model_asset":assert sha(q)==e["sha256"],str(q)
 return sha(ROOT/"binding.json")

def append_ledger(path,row):
 with Path(path).open("a",encoding="utf-8") as f:
  f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\\n");f.flush();os.fsync(f.fileno())
'''
p.write_text(s,encoding="utf-8")
