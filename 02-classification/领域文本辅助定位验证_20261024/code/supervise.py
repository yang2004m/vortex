from pathlib import Path
import hashlib,json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[1]
def dump(p,x):
 t=p.with_suffix(".writing");t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding="utf-8");os.replace(t,p)
def main():
 assert not (ROOT/"launch.json").exists(),"No duplicate supervised launch"
 p=json.loads((ROOT/"protocol.json").read_text(encoding="utf-8"));logs=ROOT/"logs"
 info={"started_unix":time.time(),"supervisor_pid":os.getpid(),"worker_script":str(ROOT/"code/run.py"),"python":p["runtime_python"],"stdout":str(logs/"run_stdout.log"),"stderr":str(logs/"run_stderr.log")}
 dump(ROOT/"launch.json",info)
 with (logs/"run_stdout.log").open("ab") as out,(logs/"run_stderr.log").open("ab") as err:
  child=subprocess.Popen([p["runtime_python"],"-B",str(ROOT/"code/run.py")],stdout=out,stderr=err,stdin=subprocess.DEVNULL,cwd=ROOT,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
  info["child_pid"]=child.pid;dump(ROOT/"process.json",info)
  code=child.wait()
  info.update(exit_code=code,ended_unix=time.time());dump(ROOT/"results"/("launcher_exit_%d.json"%os.getpid()),info)
 return code
if __name__=="__main__":sys.exit(main())
