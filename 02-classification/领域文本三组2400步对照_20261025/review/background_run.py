from pathlib import Path
import json,subprocess,sys,os,time,hashlib
R=Path(__file__).resolve().parents[1];role=sys.argv[1];assert role in ('audit','server')
p=json.loads((R/'protocol.json').read_text(encoding='utf-8-sig'))
claim=R/'review'/(role+'_background_claim.json')
with claim.open('x',encoding='utf-8') as f:json.dump({'supervisor_pid':os.getpid(),'role':role,'started_unix':time.time()},f)
py=p['runtime_python'] if role=='audit' else r'D:\CodexEnvs\classification\python.exe'
script=R/'review'/('audit_2400.py' if role=='audit' else 'journal_view_server.py');args=[py,'-B',str(script)]+(['--wait'] if role=='audit' else [])
with (R/'logs'/(role+'_stdout.log')).open('ab') as out,(R/'logs'/(role+'_stderr.log')).open('ab') as err:
 child=subprocess.Popen(args,cwd=R,stdout=out,stderr=err,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 info={'role':role,'supervisor_pid':os.getpid(),'launcher_pid':child.pid,'script':str(script),'started_unix':time.time()};(R/'review'/(role+'_background_process.json')).write_text(json.dumps(info),encoding='utf-8');code=child.wait()
info.update(exit_code=code,ended_unix=time.time());(R/'review'/(role+'_background_exit.json')).write_text(json.dumps(info),encoding='utf-8');print(json.dumps(info),flush=True);sys.exit(code)
