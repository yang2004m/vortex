import os,sys,subprocess,time,fcntl
from protocol import ROOT,BASE,read,write,utc,code_seal
def main():
    with (ROOT/'submission.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        code_seal();receipt=ROOT/'launch_receipt.json'
        if receipt.exists():
            print('EXISTING_SUBMISSION: not launching a second queue',flush=True);print(receipt.read_text(encoding='utf-8'));return
        assert not (ROOT/'run').exists(),'Unresolved run directory; inspect, no automatic retry'
        with (ROOT/'coordinator.log').open('xb') as log:
            p=subprocess.Popen([sys.executable,'-B',str(ROOT/'suite.py')],cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                env={**os.environ,'AURORA_BASE':str(BASE),'PYTHONNOUSERSITE':'1','PYTHONUNBUFFERED':'1'})
        write(receipt,dict(status='SUBMITTED',pid=p.pid,utc=utc(),jobs=27,expected_formal_updates=189540,
            command=[sys.executable,'-B',str(ROOT/'suite.py')],base_readonly=str(BASE),new_root=str(ROOT),automatic_retry=False,wall_clock_deadline=None))
        time.sleep(1);assert p.poll() is None,'Coordinator exited during startup; read coordinator.log'
        print(receipt.read_text(encoding='utf-8'))
if __name__=='__main__':main()
