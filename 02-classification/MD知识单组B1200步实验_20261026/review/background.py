"""Retained-session wrapper; durable launch/exit files. No hidden automatic restart."""
from pathlib import Path
import json,os,subprocess,sys,datetime
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from shared import read,dump,sha,utc


def main():
    mode=sys.argv[1];assert mode in ['train','server']
    p=read(ROOT/'protocol.json')
    if mode=='preflight':command=[p['runtime_python'],'-B',str(ROOT/'code/gpu_preflight.py')]
    elif mode=='train':command=[sys.executable,'-B',str(ROOT/'code/supervise.py')]
    else:command=[sys.executable,'-B',str(ROOT/'code/view_server.py'),'--port','7962']
    launch=ROOT/'review'/f'{mode}_wrapper_launch.json'
    assert not launch.exists(),'Refuse duplicate wrapper'
    record={'mode':mode,'time':utc(),'wrapper_pid':os.getpid(),'command':command,'binding_sha256':sha(ROOT/'binding.json')}
    dump(launch,record,new=True)
    with (ROOT/'logs'/f'{mode}_wrapper_stdout.log').open('xb') as out,(ROOT/'logs'/f'{mode}_wrapper_stderr.log').open('xb') as err:
        child=subprocess.Popen(command,cwd=ROOT,stdout=out,stderr=err,stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        dump(ROOT/'review'/f'{mode}_wrapper_process.json',dict(record,launcher_pid=child.pid),new=True)
        code=child.wait()
    dump(ROOT/'review'/f'{mode}_wrapper_exit.json',dict(record,exit_code=code,ended=utc()),new=True)
    print(json.dumps({'mode':mode,'exit_code':code}),flush=True)
    return code


if __name__=='__main__':sys.exit(main())
