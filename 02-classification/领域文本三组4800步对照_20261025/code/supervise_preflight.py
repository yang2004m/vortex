from pathlib import Path
import json,subprocess,sys,os,time
R=Path(__file__).resolve().parents[1]
p=json.loads((R/'protocol.json').read_text(encoding='utf-8-sig'))
claim=R/'review/preflight_claim.json'
with claim.open('x',encoding='utf-8') as f:json.dump({'supervisor_pid':os.getpid(),'started_unix':time.time()},f)
with (R/'logs/preflight_stdout.log').open('ab') as out,(R/'logs/preflight_stderr.log').open('ab') as err:
 child=subprocess.Popen([p['runtime_python'],'-B',str(R/'code/preflight_long.py')],cwd=R,stdout=out,stderr=err,stdin=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
 (R/'review/preflight_process.json').write_text(json.dumps({'supervisor_pid':os.getpid(),'launcher_pid':child.pid,'started_unix':time.time()}),encoding='utf-8')
 code=child.wait()
(R/'review/preflight_exit.json').write_text(json.dumps({'exit_code':code,'supervisor_pid':os.getpid(),'ended_unix':time.time()}),encoding='utf-8')
print(json.dumps({'preflight_exit':code}),flush=True)
sys.exit(code)
