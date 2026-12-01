from pathlib import Path
import json,sys,shutil,math
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
from common import verify_binding,sha,state_sha
import torch
from journal_view_server import tests

def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
d=R/'review/recovery_attempt_1'
assert rd(d/'launcher_exit_79836.json')['exit_code']==1
assert verify_binding(full=True)=='bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b'
assert not (R/'results/generation_journal.jsonl').exists()
js=[json.loads(z) for z in (R/'results/optimizer_journal.jsonl').read_text(encoding='utf-8').splitlines() if z.strip()];a=[z for z in js if z['event']=='started'];c=[z for z in js if z['event']=='completed'];assert len(a)==len(c)==193
assert {x['step'] for x in c}==set(range(121,314)) and all(math.isfinite(x['loss']) and math.isfinite(x['grad_norm']) for x in c)
pre=rd(R/'review/preflight.json');checked=[]
for rec in rd(R/'results/checkpoint_index.json')['records']:
 assert sha(rec['path'])==rec['file_sha256'];ck=torch.load(rec['path'],map_location='cpu',weights_only=False)
 assert ck['step']==rec['step'] and len(ck['adapter'])==144 and state_sha(ck['adapter'])==rec['adapter_state_sha256']
 assert all(torch.isfinite(v).all() for v in ck['adapter'].values()) and all(int(v['step'])==rec['step'] for v in ck['optimizer']['state'].values())
 assert ck['order_sha256']==sha(R/'data/order.json') and ck['frozen_state_sha256']==pre['frozen_training_raw_sha256'];checked.append({'step':rec['step'],'sha256':rec['file_sha256'],'strict144_finite_optimizer_step_PASS':True});del ck
assert {z['step'] for z in checked}=={200,300}
fix=tests();put(d/'journal_reader_fixture.json',fix)
put(d/'rejected_shared_read_prototype.json',{'state':'REJECTED_NOT_APPLIED','source':'review/shared_read_server.py','reason':'Controlled shared-delete open fixture still raised WinError5 on os.replace; no service or training launched with prototype','training_updates':0,'replacement':'journal-only progress endpoint, never opens mutable status file'})
put(d/'receipt.json',{'state':'PASS_READY_FOR_SAME_CONFIG_RESUME','time':datetime.now(timezone.utc).isoformat(),'original_exit_confirmed':1,'PID7480_externally_absent':True,'original_started':193,'original_completed':193,'original_last_absolute_step':313,'pipeline_last_completed_was_stale312':True,'restore_checkpoint_step':300,'replay_steps':list(range(301,314)),'projected_actual_updates_total':3253,'original_generation_calls':0,'checkpoints':checked,'IO_fix':'Only replace read-only7951service progress endpoint with append-only journal derived status; no training code monkeypatch','specific_original_lock_owner_unproven':True,'binding_unchanged':True})
put(R/'review/io_recovery_source_binding.json',{'scope':'read-only progress service and same-config recovery checks; original training binding unchanged','files':[{'path':p,'sha256':sha(R/p)} for p in ('review/journal_view_server.py','review/verify_recovery_ready.py')],'fixture':fix,'rejected_prototype_preserved':True})
print(json.dumps({'state':'PASS_READY','restore_step':300,'replay':13,'original_completed_updates':193,'projected_total':3253,'fixture':fix}),flush=True)
