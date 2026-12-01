"""Read-only live progress; no checkpoints, optimization, or process control."""
import datetime as dt,json,sys,time
from pathlib import Path
BASE=Path("/root/autodl-tmp/aurora_ablation_20261104")
RUN=BASE/"aurora_b_cloud/runs/20261104_234002"
AUTH=BASE/"completion_authorized_96"
def read(p):
 try:return json.loads(p.read_text())
 except (FileNotFoundError,ValueError):return None
def tail_event(p):
 try:lines=p.read_bytes()[-16384:].splitlines()
 except FileNotFoundError:return None
 for line in reversed(lines):
  try:return json.loads(line)
  except (ValueError,UnicodeDecodeError):continue
def render():
 jobs=read(RUN/"plan.json") or [];passed=[];failed=[];active=[]
 for j in jobs:
  n=j["job"];e=read(RUN/"process_exits"/(n+".json"));f=RUN/n
  if e is not None:
   c=read(f/"completion_receipt.json")
   if e.get("exit_code")==0 and c and c.get("status")=="PASS":passed.append(n)
   else:failed.append(n)
  elif (f/"journal.jsonl").exists():active.append((n,tail_event(f/"journal.jsonl")))
 s=read(AUTH/"status.json") or {};sub=read(AUTH/"continuation_submission.json")
 now=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y-%m-%d %H:%M:%S")
 lines=["AURORA B - LIVE CLOUD TRAINING","China time: "+now,"Confirmed completed: %d / %d"%(len(passed),len(jobs)),
        "Coordinator: "+s.get("status","Original queue"),"Total deadline: removed by user; finish the original 96 jobs",
        "Failed jobs: "+(", ".join(failed) if failed else "none"),""]
 if active:
  for n,event in active:
   event=event or {};counts=event.get("counts",{})
   config=next(j["config"] for j in jobs if j["job"]==n)
   phase=event.get("phase","")
   total=config.get("source_epochs") if phase=="source" else config.get("real_epochs")
   lines.extend(["Active experiment: "+n,"Phase: %s | Epoch: %s / %s | Batch: %s"%(phase,event.get("epoch","-"),total,event.get("batch","-")),
    "Completed optimizer updates: "+str(counts.get("optimizer_updates","-")),
    "Last journal UTC: "+str(event.get("utc","-")),"Last event: "+str(event.get("event","-")),""])
 else:lines.append("No active worker journal; reporting / scheduling / handoff may be in progress.")
 if passed:lines.extend(["Most recent completed:"]+["  "+x for x in passed[-5:]])
 failure=read(AUTH/"failure.json")
 if failure:lines.extend(["","Coordinator needs attention:",str(failure.get("traceback",""))[-1600:]])
 lines.extend(["","Refresh: 5 seconds. Ctrl+C or closing this window only stops this viewer.","Training continues independently on the server. No password is saved."])
 sys.stdout.write("\033[2J\033[H"+"\n".join(lines)+"\n");sys.stdout.flush()
 return len(passed)==96 and s.get("status")=="ALL_96_PASS"
if __name__=="__main__":
 try:
  while True:
   if render():break
   time.sleep(5)
 except KeyboardInterrupt:print("\nViewer closed; training was not interrupted.")

