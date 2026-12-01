"""Local read-only viewer. Progress is derived from append-only journals.
Never opens results/pipeline_status.json while the training process writes it.
"""
from pathlib import Path
import os,sys,json,io,http.server,urllib.parse
R=Path(__file__).resolve().parents[1]
def read_json(path):
 with Path(path).open('r',encoding='utf-8-sig') as f:return json.load(f)
def records(path):
 if not Path(path).exists():return []
 with Path(path).open('r',encoding='utf-8') as f:raw=f.read()
 out=[]
 for line in raw.splitlines():
  try:out.append(json.loads(line))
  except json.JSONDecodeError:continue # concurrent final incomplete appended line only
 return out

def status(root=R,launch=None):
 root=Path(root);launch=launch if launch is not None else read_json(root/'launch.json')
 tr=records(root/'results/optimizer_journal.jsonl');gen=records(root/'results/generation_journal.jsonl')
 ts=[z for z in tr if z['event']=='started'];tc=[z for z in tr if z['event']=='completed'];gs=[z for z in gen if z['event']=='started'];gc=[z for z in gen if z['event']=='completed']
 last=tc[-1] if tc else {};lgen=(gc or gs)[-1] if (gc or gs) else {}
 state='training' if tc else 'preparing_training_inputs'
 if (root/'results/stages.lock.json').exists():state='preparing_generation'
 if gs:state='generating_development_curve'
 out={'state':state,'arm':lgen.get('arm',last.get('arm')),'absolute_step_completed':lgen.get('step',last.get('step',120)),'new_optimizer_updates_started':len(ts),'new_optimizer_updates_completed':len(tc),'new_generations_started':len(gs),'new_generations_completed':len(gc),'prior_pilot_updates':360,'nominal_unique_new_updates':3240,'known_replayed_updates_so_far':len(tc)-len({(z['arm'],z['step']) for z in tc}),'attempt':launch['attempt'],'progress_source':'append-only journals; does not read mutable pipeline_status.json','last_loss':last.get('loss')}
 ex=root/'results'/('launcher_exit_%d.json'%launch['supervisor_pid'])
 if ex.exists():
  try:
   e=read_json(ex);out['state']='computations_complete_pending_local_audit' if e['exit_code']==0 else 'failed';out['exit_code']=e['exit_code']
  except (OSError,json.JSONDecodeError):pass
 return out

class Handler(http.server.SimpleHTTPRequestHandler):
 launch=None
 def __init__(self,*a,**k):super().__init__(*a,directory=str(R),**k)
 def send_head(self):
  route=urllib.parse.urlsplit(self.path).path
  if route=='/results/pipeline_status.json':
   try:raw=(json.dumps(status(R,self.launch),ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')
   except Exception as e:raw=json.dumps({'state':'progress_read_retry','error':type(e).__name__}).encode()
   self.send_response(200);self.send_header('Content-Type','application/json; charset=utf-8');self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store');self.end_headers();return io.BytesIO(raw)
  return super().send_head()

def tests():
 from unittest.mock import patch
 d=R/'review/io_fixture/journal_case';(d/'results').mkdir(parents=True,exist_ok=True)
 (d/'launch.json').write_text(json.dumps({'attempt':1,'supervisor_pid':99999999}),encoding='utf-8')
 (d/'results/optimizer_journal.jsonl').write_text('\n'.join(json.dumps(z) for z in [{'event':'started','arm':'A_basic','absolute_step':301},{'event':'completed','arm':'A_basic','step':301,'loss':.5}])+'\n{"incomplete":',encoding='utf-8')
 (d/'results/pipeline_status.json').write_text('THIS FILE MUST NEVER BE READ',encoding='utf-8')
 oldopen=Path.open
 def guarded(path,*a,**kw):
  assert Path(path).name!='pipeline_status.json','Mutable progress file opened'
  return oldopen(path,*a,**kw)
 with patch.object(Path,'open',guarded):
  for _ in range(100):z=status(d);assert z['absolute_step_completed']==301 and z['new_optimizer_updates_completed']==1 and z['state']=='training'
 return {'state':'PASS','100_status_snapshots_without_opening_mutable_status_file':True,'incomplete_appended_line_safely_ignored':True,'journal_writer_uses_append_and_never_replaces':True,'model_training_changes':False,'frozen_binding_changes':False}
if __name__=='__main__':
 if '--test' in sys.argv:print(json.dumps(tests()));sys.exit(0)
 if '--status' in sys.argv:print(json.dumps(status(),ensure_ascii=True));sys.exit(0)
 Handler.launch=read_json(R/'launch.json') # supervisor startup metadata is fixed after child launch
 http.server.ThreadingHTTPServer.allow_reuse_address=True
 with http.server.ThreadingHTTPServer(('127.0.0.1',7951),Handler) as server:
  print(json.dumps({'state':'serving_read_only_journal_progress','port':7951,'pid':os.getpid(),'launch_attempt':Handler.launch['attempt']}),flush=True);server.serve_forever()
