from pathlib import Path
import subprocess,sys,json,time,os,hashlib,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def utc():return datetime.now(timezone.utc).isoformat()
def dump(p,x):p=Path(p);t=p.with_name(p.name+'.writing.'+str(os.getpid()));t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
 assert not (ROOT/'process.json').exists(),'No duplicate driver';process={'driver_pid':os.getpid(),'python':sys.executable,'started_utc':utc(),'root':str(ROOT)};dump(ROOT/'process.json',process)
 for stage in ['train','evaluate','audit']:
  stdout=ROOT/('logs/'+stage+'_stdout.log');stderr=ROOT/('logs/'+stage+'_stderr.log');command=[sys.executable,'-B',str(ROOT/('code/'+stage+'.py'))]
  with stdout.open('w',encoding='utf-8') as a,stderr.open('w',encoding='utf-8') as b:
   child=subprocess.Popen(command,stdout=a,stderr=b,cwd=str(ROOT));process.update(stage=stage,child_pid=child.pid);dump(ROOT/'process.json',process);dump(ROOT/'results/pipeline_status.json',{'state':stage+'_running','driver_pid':os.getpid(),'child_pid':child.pid,'time':utc()});ret=child.wait()
  dump(ROOT/('results/'+stage+'_exit.json'),{'stage':stage,'pid':child.pid,'exit_code':ret,'time':utc(),'stdout_sha256':sha(stdout),'stderr_sha256':sha(stderr)})
  if ret:raise RuntimeError(stage+' exited '+str(ret))
 dump(ROOT/'results/pipeline_status.json',{'state':'bounded_training_eval_numeric_audit_complete_visual_review_pending','driver_pid':os.getpid(),'finished_utc':utc(),'entire_project_complete':False});dump(ROOT/'results/launcher_exit.json',{'exit_code':0,'driver_pid':os.getpid(),'time':utc()})
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/driver_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'time':utc()});dump(ROOT/'results/launcher_exit.json',{'exit_code':1,'driver_pid':os.getpid(),'time':utc()});raise
