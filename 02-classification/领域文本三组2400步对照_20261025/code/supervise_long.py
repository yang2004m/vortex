from pathlib import Path
import json,sys,subprocess,os,time
R=Path(__file__).resolve().parents[1]
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,x):
 t=p.with_suffix('.writing');t.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8');os.replace(t,p)
def main():
 resume='--resume' in sys.argv;launch=R/'launch.json';attempt=0;prior=None
 if launch.exists():
  assert resume,'Refuse duplicate launch';old=rd(launch);receipt=R/'results'/('launcher_exit_%d.json'%old['supervisor_pid']);assert receipt.exists() and rd(receipt)['exit_code']!=0,'Resume requires durable previous failed exit';prior=str(receipt);attempt=old['attempt']+1
 else:assert not resume
 claim=R/'results'/('supervisor_claim_attempt_%d.json'%attempt)
 with claim.open('x',encoding='utf-8') as f:json.dump({'pid':os.getpid(),'attempt':attempt,'time':time.time()},f)
 p=rd(R/'protocol.json');info={'attempt':attempt,'supervisor_pid':os.getpid(),'started_unix':time.time(),'initial_started_unix':old['initial_started_unix'] if prior else time.time(),'python':p['runtime_python'],'worker':str(R/'code/run_long.py'),'stdout':str(R/'logs'/('run_%d_stdout.log'%attempt)),'stderr':str(R/'logs'/('run_%d_stderr.log'%attempt)),'previous_failed_exit_receipt':prior}
 put(launch,info)
 with Path(info['stdout']).open('ab') as out,Path(info['stderr']).open('ab') as err:
  child=subprocess.Popen([p['runtime_python'],'-B',info['worker']]+(['--resume'] if resume else []),cwd=R,stdout=out,stderr=err,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));info['child_pid']=child.pid;put(R/'process.json',info);put(launch,info);code=child.wait()
 info.update(exit_code=code,ended_unix=time.time());put(R/'results'/('launcher_exit_%d.json'%os.getpid()),info)
 return code
if __name__=='__main__':sys.exit(main())
