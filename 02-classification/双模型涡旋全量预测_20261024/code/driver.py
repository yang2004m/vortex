from job_io import *
import subprocess,traceback,argparse

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--resume',action='store_true');args=ap.parse_args();claim=ROOT/'driver_claim.json'
 if claim.exists():assert args.resume,'Existing driver claim: inspect process and durable exits before an explicit resume'
 dump(claim,dict(pid=os.getpid(),started_utc=utc(),explicit_resume=args.resume));binding=verify_binding();budget();dump(ROOT/'process.json',dict(driver_pid=os.getpid(),state='running',binding_sha256=binding,started_utc=utc()));start=time.perf_counter()
 for model in ['detector','qwen']:
  if (ROOT/'results'/('status_'+model+'.json')).exists() and read(ROOT/'results'/('status_'+model+'.json'))['state']=='complete':continue
  out=ROOT/'logs'/(model+'_'+str(os.getpid())+'_stdout.log');err=out.with_name(out.name.replace('stdout','stderr'));python=P[model]['runtime_python'];cmd=[python,'-B',str(ROOT/'code'/(model+'_worker.py'))]
  with out.open('wb') as fo,err.open('wb') as fe:
   child=subprocess.Popen(cmd,cwd=ROOT,stdout=fo,stderr=fe,creationflags=subprocess.CREATE_NO_WINDOW)
   dump(ROOT/'launch.json',dict(driver_pid=os.getpid(),active_model=model,child_pid=child.pid,command=cmd,stdout=str(out),stderr=str(err),time=utc(),binding_sha256=binding));dump(ROOT/'results/pipeline_status.json',dict(state='predicting',active_model=model,driver_pid=os.getpid(),child_pid=child.pid,total=P['cases'],time=utc(),binding_sha256=binding));print(json.dumps({'event':'worker_started','model':model,'pid':child.pid}),flush=True)
   while child.poll() is None:
    if time.perf_counter()-start>12*3600:child.terminate();child.wait(timeout=30);raise TimeoutError('Twelve-hour inference bound reached; partial results retained')
    time.sleep(5)
   code=child.returncode
  dump(ROOT/'results'/(model+'_exit_'+str(child.pid)+'.json'),dict(exit_code=code,pid=child.pid,time=utc(),stdout=str(out),stderr=str(err)));assert code==0,(model,code,str(err));refresh(exports=True)
 counts=refresh(exports=True);assert all(x['completed']==P['cases'] for x in counts.values());dump(ROOT/'results/pipeline_status.json',dict(state='all_predictions_complete_pending_local_audit',time=utc(),counts=counts,training_updates=0,binding_sha256=binding));dump(ROOT/'process.json',dict(driver_pid=os.getpid(),state='exited_successfully',finished_utc=utc(),binding_sha256=binding));print(json.dumps({'event':'all_predictions_complete','counts':counts}),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:dump(ROOT/('results/driver_failure_'+str(os.getpid())+'.json'),dict(time=utc(),error=repr(e),traceback=traceback.format_exc()));dump(ROOT/'results/pipeline_status.json',dict(state='failed',time=utc(),error=repr(e)));raise
