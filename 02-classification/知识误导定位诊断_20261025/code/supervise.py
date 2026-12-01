from pathlib import Path
import sys,os,json,subprocess,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent.parent
def utc():return datetime.now(timezone.utc).isoformat()
def write(p,d):
 with Path(p).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2)
def main():
 claim=ROOT/'results/run.claim'
 with claim.open('x',encoding='utf-8') as f:f.write(str(os.getpid()))
 p=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'));write(ROOT/'launch.json',{'time':utc(),'supervisor_pid':os.getpid(),'runtime_python':sys.executable,'command':[sys.executable,'-B',str(ROOT/'code/run.py')],'automatic_retry':False})
 env=dict(os.environ);env['PYTHONDONTWRITEBYTECODE']='1'
 with (ROOT/'logs/run_stdout.log').open('x',encoding='utf-8') as out,(ROOT/'logs/run_stderr.log').open('x',encoding='utf-8') as err:
  child=subprocess.Popen([sys.executable,'-B',str(ROOT/'code/run.py')],cwd=str(ROOT),stdout=out,stderr=err,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
  write(ROOT/'process.json',{'time':utc(),'supervisor_pid':os.getpid(),'worker_pid':child.pid,'runtime_python':sys.executable})
  code=child.wait()
 write(ROOT/'results/supervisor_exit.json',{'time':utc(),'supervisor_pid':os.getpid(),'worker_pid':child.pid,'exit_code':code})
 if code:sys.exit(code)
 with (ROOT/'logs/audit_stdout.log').open('x',encoding='utf-8') as out,(ROOT/'logs/audit_stderr.log').open('x',encoding='utf-8') as err:
  code=subprocess.call([sys.executable,'-B',str(ROOT/'review/analyze.py')],cwd=str(ROOT),stdout=out,stderr=err,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 write(ROOT/'results/audit_exit.json',{'time':utc(),'exit_code':code})
 print(json.dumps({'event':'diagnostic_run_and_local_audit_finished','audit_exit_code':code}),flush=True)
 if code:sys.exit(code)
if __name__=='__main__':
 try:main()
 except BaseException:
  traceback.print_exc();raise
