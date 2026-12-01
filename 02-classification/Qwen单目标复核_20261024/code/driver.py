from pathlib import Path
import sys,subprocess,json,time,os,hashlib,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
def utc():return datetime.now(timezone.utc).isoformat()
def dump(p,x):p=Path(p);t=p.with_name(p.name+'.writing.'+str(os.getpid()));t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 assert not (ROOT/'process.json').exists(),'No duplicate driver';status={'driver_pid':os.getpid(),'python':sys.executable,'started_utc':utc()};dump(ROOT/'process.json',status)
 for stage in ['evaluate','audit']:
  out=ROOT/('logs/'+stage+'_stdout.log');err=ROOT/('logs/'+stage+'_stderr.log')
  with out.open('w',encoding='utf-8') as a,err.open('w',encoding='utf-8') as b:
   child=subprocess.Popen([sys.executable,'-B',str(ROOT/('code/'+stage+'.py'))],cwd=ROOT,stdout=a,stderr=b);status.update(stage=stage,child_pid=child.pid);dump(ROOT/'process.json',status);dump(ROOT/'results/pipeline_status.json',{'state':stage+'_running','driver_pid':os.getpid(),'child_pid':child.pid,'time':utc()});ret=child.wait()
  dump(ROOT/('results/'+stage+'_exit.json'),{'stage':stage,'pid':child.pid,'exit_code':ret,'stdout_sha256':sha(out),'stderr_sha256':sha(err),'time':utc()})
  if ret:raise RuntimeError(stage+' exited '+str(ret))
 dump(ROOT/'results/pipeline_status.json',{'state':'single_subset_rerun_complete_local_numeric_audit','optimizer_updates':0,'generation_calls':46,'time':utc(),'entire_project_complete':False});dump(ROOT/'results/launcher_exit.json',{'exit_code':0,'driver_pid':os.getpid(),'time':utc()})
 entries=[{'path':str(p.relative_to(ROOT)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(ROOT.rglob('*')) if p.is_file() and p.name!='reproduction_manifest.json' and '.writing.' not in p.name];binding=json.loads((ROOT/'binding.json').read_text(encoding='utf-8'));dump(ROOT/'reproduction_manifest.json',{'local_entries':entries,'external_read_only_entries':[e for e in binding['files'] if e['scope']!='local'],'actual_optimizer_updates':0,'actual_generation_calls':46,'time':utc(),'independent_P2':False,'entire_research_complete':False})
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('results/driver_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc(),'time':utc()});dump(ROOT/'results/launcher_exit.json',{'exit_code':1,'time':utc()});raise
