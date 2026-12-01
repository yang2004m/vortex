from pathlib import Path
import sys,json,shutil,math
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
from common import sha,verify_binding,state_sha
import torch
from shared_read_server import tests

def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
d=R/'review/recovery_attempt_1';assert not d.exists();d.mkdir()
for n in ('launch.json','process.json','results/pipeline_status.json','results/launcher_exit_79836.json','results/failure_7480.json','review/audit_failure.json'):
 p=R/n;assert p.exists();shutil.copyfile(p,d/Path(n).name)
residual=R/'results/pipeline_status.json.writing'
if residual.exists():shutil.copyfile(residual,d/'pipeline_status.uncommitted_writing.json')
assert rd(R/'results/launcher_exit_79836.json')['exit_code']==1
assert verify_binding(full=True)=='bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b'
assert not (R/'results/generation_journal.jsonl').exists()
js=[json.loads(z) for z in (R/'results/optimizer_journal.jsonl').read_text(encoding='utf-8').splitlines() if z.strip()];a=[z for z in js if z['event']=='started'];c=[z for z in js if z['event']=='completed']
assert len(a)==len(c)==193 and {x['step'] for x in c}==set(range(121,314))
assert all(math.isfinite(z['loss']) and math.isfinite(z['grad_norm']) and z['nonzero_gradient_tensors']==144 for z in c)
pre=rd(R/'review/preflight.json');cp=[]
for rec in rd(R/'results/checkpoint_index.json')['records']:
 assert sha(rec['path'])==rec['file_sha256'];ck=torch.load(rec['path'],map_location='cpu',weights_only=False)
 assert ck['step']==rec['step'] and len(ck['adapter'])==144 and state_sha(ck['adapter'])==rec['adapter_state_sha256']
 assert all(torch.isfinite(v).all() for v in ck['adapter'].values()) and len(ck['optimizer']['state'])==144 and all(int(v['step'])==rec['step'] for v in ck['optimizer']['state'].values())
 assert ck['frozen_state_sha256']==pre['frozen_training_raw_sha256'] and ck['initial_adapter_sha256']==pre['initial_adapter_sha256']
 assert ck['order_sha256']==sha(R/'data/order.json');cp.append({'step':rec['step'],'sha256':rec['file_sha256'],'full144_keys_and_optimizer_steps_finite':True});del ck
assert {z['step'] for z in cp}=={200,300}
fixture=tests();put(d/'io_read_fixture.json',fixture)
put(d/'receipt.json',{'state':'PASS_READY_FOR_SAME_CONFIG_RESUME','time':datetime.now(timezone.utc).isoformat(),'original_exit_confirmed_durable':1,'original_PID_externally_confirmed_absent':7480,'original_started_updates':193,'original_completed_updates':193,'original_final_completed_absolute_step':313,'pipeline_status_was_stale_at312':True,'resume_checkpoint':300,'replay_steps':list(range(301,314)),'anticipated_total_completed_updates_if_no_further_failure':3253,'original_generation_calls':0,'checkpoints':cp,'binding_sha256_unchanged':'bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b','fix_scope':'Only replace read-only7951HTTP server with shared-delete reads; frozen training files and exact supervisor --resume unchanged','failure_location':'os.replace progress JSON after313 update','original_lock_owner_not_proven':True})
put(R/'review/io_recovery_source_binding.json',{'scope':'read-only file serving and recovery verification; no training source or configuration edits','files':[{'path':p,'sha256':sha(R/p)} for p in ('review/shared_read_server.py','review/verify_recovery_1.py')],'fixture':fixture,'frozen_training_binding_unchanged':True})
print(json.dumps({'state':'PASS_READY','resume_at':300,'replay_steps':13,'completed_before_failure':193,'future_actual_total':3253,'io_fixture':fixture}),flush=True)
