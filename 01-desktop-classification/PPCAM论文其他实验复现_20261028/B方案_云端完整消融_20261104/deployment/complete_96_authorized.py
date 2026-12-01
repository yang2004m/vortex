"""Explicit user-authorized coordinator handoff; never interrupt a training worker."""
import argparse,datetime as dt,fcntl,hashlib,json,os,signal,subprocess,sys,time,traceback,shutil
from pathlib import Path
BASE=Path("/root/autodl-tmp/aurora_ablation_20261104")
PKG=BASE/"aurora_b_cloud"
RUN=PKG/"runs/20261104_234002"
OUT=BASE/"completion_authorized_96"
OLD=18564
EXPECTED="306f860a96f4a559f2966cc4f43f4cf39af43215e4110f59c987ceed253e8d7e"
def utc():return dt.datetime.now(dt.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,o):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+".tmp")
 q.write_text(json.dumps(o,indent=2));os.replace(q,p)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def proc(pid):
 try:
  raw=Path(f"/proc/{pid}/stat").read_text();tail=raw[raw.rfind(")")+2:].split()
  cmd=Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0",b" ").decode()
  return dict(pid=pid,state=tail[0],ppid=int(tail[1]),start=tail[19],cmd=cmd)
 except FileNotFoundError:return None
def processes():
 return [p for q in Path("/proc").iterdir() if q.name.isdigit() and (p:=proc(int(q.name)))]
def workers():return [p for p in processes() if "worker.py" in p["cmd"] and str(RUN) in p["cmd"] and p["state"]!="Z"]
def reports():return [p for p in processes() if "report.py" in p["cmd"] and str(RUN) in p["cmd"] and p["state"]!="Z"]
def verify_jobs(jobs,allow_missing=True):
 ok=[]
 for j in jobs:
  name=j["job"];e=RUN/"process_exits"/(name+".json");f=RUN/name
  if not e.exists():
   if f.exists():assert allow_missing,"Unresolved previous worker folder "+name
   continue
  er=read(e);assert er["exit_code"]==0 and not er.get("timeout",False),("Failed worker; no retry",name,er)
  cr=read(f/"completion_receipt.json")
  assert cr["status"]=="PASS" and not cr.get("fixture_only",False),name
  tr=read(f/"training_receipt.json")
  assert cr["counts"]==tr["counts"],("Counter mismatch",name)
  ok.append(dict(job=name,status="PASS",exit_code=0,counts=cr["counts"],seconds=er.get("seconds")))
 return ok
def validate_policy(p):
 assert p["completion_target"]==96 and p["remove_total_deadline"] is True
 assert p["current_worker_must_finish_naturally"] is True
 assert p["sealed_training_code_unchanged"] is True and p["no_failed_job_retry"] is True
def main(check=False):
 if check:
  validate_policy(read(OUT/"authorization.json"))
  assert float("inf")>time.time()
  write(OUT/"logic_check.json",dict(status="PASS",utc=utc(),gpu_forwards=0,optimizer_updates=0,
        checks=["policy","infinite total deadline parse"],note="Live process and receipt checks occur before handoff"))
  return
 OUT.mkdir(exist_ok=True)
 with (OUT/"coordinator.lock").open("a") as lf:
  fcntl.flock(lf,fcntl.LOCK_EX|fcntl.LOCK_NB)
  validate_policy(read(OUT/"authorization.json"))
  assert not (OUT/"handoff_started.json").exists(),"No automatic repeat"
  sys.path.insert(0,str(PKG))
  from pipeline import verify_code,verify_assets
  from common import canonical
  assert verify_code()==EXPECTED
  anchor=read(RUN/"run.json");assert anchor["code_sha"]==EXPECTED
  assert verify_assets()==anchor["assets_sha"]
  jobs=read(RUN/"plan.json");assert len(jobs)==96 and len({j["job"] for j in jobs})==96
  initial=proc(OLD);assert initial and "pipeline.py" in initial["cmd"] and str(RUN) in initial["cmd"]
  write(OUT/"handoff_started.json",dict(utc=utc(),old_pipeline=initial,old_anchor=anchor,
       code_sha=EXPECTED,coordinator_pid=os.getpid(),active_workers=workers()))
  write(OUT/"status.json",dict(status="WAITING_FOR_NATURAL_WORKER_COMPLETION",utc=utc(),old_pipeline_pid=OLD))
  stopped=False
  try:
   while True:
    p=proc(OLD);assert p and p["start"]==initial["start"],"Old coordinator exited before handoff"
    # pipeline starts report.py only AFTER reaping worker and saving process exit and queue status.
    rr=[q for q in reports() if q["ppid"]==OLD]
    if rr and not workers():
     os.kill(OLD,signal.SIGSTOP);stopped=True
     p=proc(OLD)
     deadline=time.monotonic()+3
     while p and p["state"] not in ("T","t") and time.monotonic()<deadline:
      time.sleep(.01);p=proc(OLD)
     assert p and p["state"] in ("T","t")
     rr2=[q for q in reports() if q["ppid"]==OLD]
     if workers() or not rr2:
      os.kill(OLD,signal.SIGCONT);stopped=False;time.sleep(.05);continue
     completed=verify_jobs(jobs,allow_missing=False)
     # No unrecorded training folders: all existing jobs must be formally completed.
     names={q["job"] for q in completed}
     assert all(not (RUN/j["job"]).exists() or j["job"] in names for j in jobs)
     write(OUT/"boundary_verified.json",dict(status="PASS",utc=utc(),old_pipeline=p,
          report_processes=rr2,active_workers=[],verified_completed=completed,
          current_training_worker_interrupted=False))
     # Let the CPU report finish while the dispatcher stays suspended.
     while any(q["ppid"]==OLD for q in reports()):time.sleep(.1)
     backup=OUT/"pre_handoff_records";backup.mkdir(exist_ok=False)
     hashes={}
     for n in ("run.json","plan.json","queue_status.json","suite_receipt.json"):
      src=RUN/n
      if src.exists():shutil.copy2(src,backup/n);hashes[n]=digest(src)
     write(backup/"manifest.json",dict(utc=utc(),sha256=hashes))
     assert not workers()
     # Retire only the idle dispatcher; no process group signal, no worker signal.
     os.kill(OLD,signal.SIGTERM);os.kill(OLD,signal.SIGCONT);stopped=False
     break
    assert time.time()<anchor["deadline"]-120,"Safe handoff window closing; inspect, do not kill worker"
    time.sleep(.025)
  finally:
   if stopped and proc(OLD):os.kill(OLD,signal.SIGCONT)
  limit=time.monotonic()+30
  while proc(OLD) and proc(OLD)["state"]!="Z" and time.monotonic()<limit:time.sleep(.1)
  assert not proc(OLD) or proc(OLD)["state"]=="Z","Old dispatcher still live"
  write(OUT/"dispatcher_retired.json",dict(utc=utc(),intentional=True,old_pipeline_pid=OLD,
       old_pipeline_retired_after_worker_exit=True,no_worker_interrupted=True,
       reason="Explicit user revoked total deadline; old dispatcher cached it in memory"))
  # Acquire the SAME wrapper and GPU locks before dispatching any new work.
  with (PKG/"runtime/launch.lock").open("a") as pl:
   limit=time.monotonic()+30
   while True:
    try:fcntl.flock(pl,fcntl.LOCK_EX|fcntl.LOCK_NB);break
    except BlockingIOError:
     assert time.monotonic()<limit,"Old wrapper lock not released";time.sleep(.1)
   gl=Path("/tmp")/("aurora_b_"+canonical(os.environ.get("CUDA_VISIBLE_DEVICES","0"))[:12]+".lock")
   with gl.open("a") as gf:
    fcntl.flock(gf,fcntl.LOCK_EX|fcntl.LOCK_NB)
    from runtime import idle_gpu
    assert not workers();idle_gpu()
    previous=verify_jobs(jobs,allow_missing=False);passed={q["job"] for q in previous}
    write(OUT/"continuation_submission.json",dict(status="STARTED",utc=utc(),pid=os.getpid(),
          reused=len(previous),remaining=96-len(previous),total=96,total_deadline=None,
          old_anchor_unchanged=digest(RUN/"run.json")==hashes["run.json"],
          training_source_sha=EXPECTED,new_preflight=0,new_encoder_images=0,automatic_retry=False))
    statuses=[]
    for j in jobs:
     name=j["job"];folder=RUN/name;e=RUN/"process_exits"/(name+".json")
     if name in passed:
      prior=next(q for q in previous if q["job"]==name);statuses.append(prior);continue
     assert not folder.exists() and not e.exists(),"Unresolved existing job; no replay"
     assert shutil.disk_usage(RUN).free>=20*1024**3,"Free disk below20GiB"
     assert sum(p.stat().st_size for p in RUN.rglob("*") if p.is_file())<=60*1024**3
     assert verify_code()==EXPECTED;idle_gpu()
     write(OUT/"status.json",dict(status="RUNNING_UNTIL_96",utc=utc(),completed=len(statuses),
           active_job=name,total=96,total_deadline=None))
     command=[str(PKG/".venv/bin/python"),"-B","worker.py","--job",str(RUN/"configs"/(name+".json")),
              "--out",str(folder),"--deadline","inf","--cache-device",anchor["cache_device"],
              "--max-job-seconds",str(anchor["per_job_hours"]*3600)]
     started=time.time()
     with (RUN/(name+".log")).open("x") as log:
      child=subprocess.Popen(command,cwd=PKG,stdout=log,stderr=subprocess.STDOUT)
      write(OUT/"active_submission.json",dict(utc=utc(),job=name,pid=child.pid,deadline=None))
      code=child.wait()
     result=dict(exit_code=code,timeout=False,pid=child.pid,utc=utc(),seconds=time.time()-started,
                 authorized_total_deadline_removed=True,authorization=str(OUT/"authorization.json"))
     write(e,result)
     assert code==0,("Worker failed; no automatic retry",name,code)
     good=verify_jobs([j],allow_missing=False);assert len(good)==1
     statuses.extend(good)
     write(RUN/"queue_status.json",dict(utc=utc(),finished=statuses,total=96,
          authorization=str(OUT/"authorization.json")))
     with (OUT/"reports.log").open("a") as log:
      subprocess.run([str(PKG/".venv/bin/python"),"-B","report.py","--run",str(RUN)],
                     cwd=PKG,stdout=log,stderr=subprocess.STDOUT,check=True)
    final=verify_jobs(jobs,allow_missing=False);assert len(final)==96 and not workers()
    assert verify_code()==EXPECTED and verify_assets()==anchor["assets_sha"]
    write(RUN/"suite_receipt.json",dict(status="PASS",utc=utc(),completed=96,total=96,statuses=final,
          automatic_retry=False,budget_reset=False,original_anchor_preserved=True,
          total_deadline_removed_by_user=True,authorization=str(OUT/"authorization.json"),
          real_localization_metrics_computed=False))
    write(OUT/"completion_receipt.json",dict(status="PASS",utc=utc(),completed=96,total=96,
          formal_updates=sum(x["counts"]["optimizer_updates"] for x in final),
          no_failed_job_retry=True,no_worker_interrupted=True,training_source_sha=EXPECTED))
    write(OUT/"status.json",dict(status="ALL_96_PASS",utc=utc(),completed=96,total=96))
if __name__=="__main__":
 try:main("--check-only" in sys.argv)
 except BaseException:
  OUT.mkdir(exist_ok=True)
  write(OUT/"failure.json",dict(utc=utc(),traceback=traceback.format_exc(),automatic_retry=False))
  write(OUT/"status.json",dict(status="FAILED_NO_AUTOMATIC_RETRY",utc=utc()))
  raise

