import os,sys,subprocess,fcntl,argparse
from fast_common import ROOT,ORIGINAL,BASE,verify,read,write,utc
def main(train=False):
    with (ROOT/'submission.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);verify()
        name='training_launch_receipt.json' if train else 'optimization_launch_receipt.json';receipt=ROOT/name
        if receipt.exists():print('EXISTING_SUBMISSION; no duplicate queue\n'+receipt.read_text());return
        if train:
            assert read(ROOT/'optimization_exit.json')['exit_code']==0
            assert read(ROOT/'run/optimization_receipt.json')['status']=='PASS'
            assert not (ROOT/'coordinator_exit.json').exists(),'Previous formal attempt exists; no automatic restart'
        else:assert not (ROOT/'run').exists(),'Previous optimization attempt exists; preserve history'
        with (ROOT/('training.log' if train else 'optimization.log')).open('xb') as log:
            p=subprocess.Popen([sys.executable,'-B',str(ROOT/'fast_suite.py')]+(['--train'] if train else []),cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,
                env={**os.environ,'AURORA_BASE':str(BASE),'AURORA_ORIGINAL':str(ORIGINAL),'PYTHONUNBUFFERED':'1','PYTHONNOUSERSITE':'1'})
        write(receipt,dict(status='SUBMITTED',mode='core9_training' if train else 'optimization_only',pid=p.pid,utc=utc(),automatic_retry=False,
            old_run_paused=True,reused_completed=1,new_formal_jobs=8 if train else 0,training_auto_starts_after_optimization=False))
        print(receipt.read_text())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');a=p.parse_args();main(a.train)
