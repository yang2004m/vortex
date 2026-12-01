from shared import *
import subprocess,sys,traceback

def main():
    assert not (ROOT/'review/launch.json').exists(),'Duplicate launch refused; recovery requires manual audit'
    p=read(ROOT/'protocol.json');code=1
    info={'supervisor_pid':os.getpid(),'started_utc':utc(),'runtime_python':p['runtime_python'],
          'binding_sha256':sha(ROOT/'binding.json'),'automatic_resume':False,'training_updates':0}
    put(ROOT/'review/launch.json',info)
    try:
        with (ROOT/'logs/worker_stdout.log').open('ab') as out,(ROOT/'logs/worker_stderr.log').open('ab') as err:
            child=subprocess.Popen([p['runtime_python'],'-B',str(ROOT/'code/run.py')],cwd=ROOT,stdout=out,stderr=err,
                stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            put(ROOT/'review/process.json',dict(info,worker_pid=child.pid))
            code=child.wait()
        put(ROOT/'review/worker_exit.json',{'exit_code':code,'worker_pid':child.pid,'time':utc()})
        if code==0:
            with (ROOT/'logs/audit_stdout.log').open('ab') as out,(ROOT/'logs/audit_stderr.log').open('ab') as err:
                audit=subprocess.Popen([p['runtime_python'],'-B',str(ROOT/'code/audit.py')],cwd=ROOT,stdout=out,stderr=err,
                    stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                auditcode=audit.wait()
            put(ROOT/'review/audit_exit.json',{'exit_code':auditcode,'pid':audit.pid,'time':utc()})
            code=auditcode
    except BaseException:
        put(ROOT/'review/supervisor_failure.json',{'traceback':traceback.format_exc(),'time':utc()});code=1
    finally:put(ROOT/'review/supervisor_exit.json',dict(info,exit_code=code,ended_utc=utc()))
    return code

if __name__=='__main__':sys.exit(main())
