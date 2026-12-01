from shared import *
import subprocess,sys


def main():
    assert not (ROOT/'launch.json').exists(), 'Refuse duplicate launch; no automatic recovery'
    p=read(ROOT/'protocol.json');pre=read(ROOT/'review/preflight_reuse.json')
    assert pre['state']=='PASS' and pre['forecast']['fits_authorized_wall_budget']
    binding=verify_binding(full=True)
    assert pre['source_binding_sha256']==p['preflight_reuse']['binding_sha256']
    launch={'supervisor_pid':os.getpid(),'time':utc(),'binding_sha256':binding,'automatic_resume':False,
            'worker':str(ROOT/'code/run.py'),'stdout':str(ROOT/'logs/run_0_stdout.log'),
            'stderr':str(ROOT/'logs/run_0_stderr.log')}
    dump(ROOT/'launch.json',launch,new=True)
    with Path(launch['stdout']).open('xb') as out,Path(launch['stderr']).open('xb') as err:
        child=subprocess.Popen([p['runtime_python'],'-B',launch['worker']],cwd=ROOT,stdout=out,stderr=err,
            stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        dump(ROOT/'process.json',dict(launch,launcher_child_pid=child.pid),new=True)
        code=child.wait()
    exit_receipt=dict(launch,worker_launcher_exit_code=code,ended=utc())
    dump(ROOT/'review/worker_exit.json',exit_receipt,new=True)
    if code==0:
        with (ROOT/'logs/audit_stdout.log').open('xb') as out,(ROOT/'logs/audit_stderr.log').open('xb') as err:
            audit=subprocess.Popen([p['runtime_python'],'-B',str(ROOT/'code/audit.py')],cwd=ROOT,stdout=out,stderr=err,
                stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            code=audit.wait()
        dump(ROOT/'review/audit_exit.json',{'exit_code':code,'time':utc()},new=True)
    dump(ROOT/'review/supervisor_exit.json',dict(exit_receipt,exit_code=code),new=True)
    return code


if __name__=='__main__':
    sys.exit(main())
