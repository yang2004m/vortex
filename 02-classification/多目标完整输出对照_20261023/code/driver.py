from pathlib import Path
import os,sys,json,time,subprocess,hashlib,traceback
ROOT=Path(__file__).resolve().parent.parent
import psutil

def dump(p,x):
 tmp=p.with_name(p.name+'.writing.'+str(os.getpid()));tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
 for attempt in range(40):
  try:os.replace(tmp,p);break
  except PermissionError:
   if attempt==39:raise
   time.sleep(0.05)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 lock=ROOT/'results/driver.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
 binding=json.loads((ROOT/'binding.json').read_text(encoding='utf-8'))
 for x in binding['files']:assert sha(ROOT/x['path'])==x['sha256']
 state={'state':'starting','driver_pid':os.getpid(),'phases':[],'binding_sha256':sha(ROOT/'binding.json')};dump(ROOT/'results/pipeline_status.json',state)
 for phase,script,limit in [('training','code/train.py',7400),('evaluation','code/evaluate.py',7600),('mechanism','code/mechanism.py',900),('local_audit','review/audit_results.py',900)]:
  out=ROOT/('logs/'+phase+'_stdout.log');err=ROOT/('logs/'+phase+'_stderr.log');t=time.monotonic()
  with out.open('wb') as fo,err.open('wb') as fe:
   env=os.environ.copy();env['PYTHONIOENCODING']='utf-8';env['PYTHONDONTWRITEBYTECODE']='1';env['TEMP']=str(ROOT/'tmp');env['TMP']=str(ROOT/'tmp')
   child=subprocess.Popen([sys.executable,'-B',str(ROOT/script)],cwd=ROOT,stdout=fo,stderr=fe,env=env,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
   run={'phase':phase,'stub_pid':child.pid,'script':str(ROOT/script),'stdout':str(out),'stderr':str(err),'start_unix':time.time(),'observed_processes':{},'sampled_tree_peak_RSS_MiB':0.0};state.update(state=phase,current=run);dump(ROOT/'process.json',{'driver_pid':os.getpid(),'child_pid':child.pid,'phase':phase,'script':str(ROOT/script)});dump(ROOT/'results/pipeline_status.json',state);print(json.dumps({'event':'phase_started','phase':phase,'child_pid':child.pid}),flush=True)
   while child.poll() is None:
    rss=0
    try:
     tree=[psutil.Process(child.pid)]+psutil.Process(child.pid).children(recursive=True)
     for item in tree:
      try:
       rss+=item.memory_info().rss;run['observed_processes'][str(item.pid)]={'pid':item.pid,'ppid':item.ppid(),'command':item.cmdline()}
      except psutil.Error:pass
    except psutil.Error:pass
    run['sampled_tree_peak_RSS_MiB']=max(run['sampled_tree_peak_RSS_MiB'],rss/2**20)
    run['elapsed_seconds']=time.monotonic()-t;dump(ROOT/'results/pipeline_status.json',state)
    if run['elapsed_seconds']>limit:
     for item in reversed(tree):
      try:item.terminate()
      except psutil.Error:pass
     child.wait(timeout=20);raise TimeoutError(phase+' wall budget exceeded')
    time.sleep(2)
   run.update(exit_code=child.returncode,elapsed_seconds=time.monotonic()-t,end_unix=time.time());state['phases'].append(run);dump(ROOT/('results/'+phase+'_exit.json'),run);dump(ROOT/'results/pipeline_status.json',state)
   print(json.dumps({'event':'phase_exited','phase':phase,'exit_code':child.returncode,'seconds':run['elapsed_seconds']}),flush=True)
   if child.returncode!=0:raise RuntimeError(phase+' failed; original logs and artifacts retained')
 state.update(state='computations_and_local_numeric_audit_complete_pending_visual_review',exit_code=0);state.pop('current',None);dump(ROOT/'results/pipeline_status.json',state);dump(ROOT/('results/launcher_exit_'+str(os.getpid())+'.json'),state)
if __name__=='__main__':
 try:main()
 except Exception as e:
  fail={'state':'pipeline_failed','driver_pid':os.getpid(),'exit_code':1,'error':repr(e),'traceback':traceback.format_exc()};dump(ROOT/('results/launcher_exit_'+str(os.getpid())+'.json'),fail);dump(ROOT/'results/pipeline_failure.json',fail);traceback.print_exc();sys.exit(1)
