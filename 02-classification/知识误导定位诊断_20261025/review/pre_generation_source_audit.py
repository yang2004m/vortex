from pathlib import Path
import json,hashlib,shutil,ast,sys
from datetime import datetime,timezone
R=Path('D:/classification/知识误导定位诊断_20261025')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
assert not (R/'results/generation_journal.jsonl').exists() and not (R/'results/run.claim').exists()
hist=R/'review/setup_history/source_audit_revision1';hist.mkdir()
for n in ['binding.json','review/analyze.py','review/work_status.json']:
 q=hist/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(R/n,q)
q=R/'review/analyze.py';text=q.read_text(encoding='utf-8')
old="def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()"
new="def sha(p):\n h=hashlib.sha256()\n with Path(p).open('rb') as f:\n  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)\n return h.hexdigest()"
assert text.count(old)==1
q.write_text(text.replace(old,new),encoding='utf-8')
for q in R.rglob('*.py'):ast.parse(q.read_text(encoding='utf-8'),filename=str(q))
p=read(R/'protocol.json');sys.path.insert(0,p['dependency_path']);sys.path.insert(0,str(R/'code'));sys.path.insert(0,str(R/'review'))
import analyze
fixture=analyze.fixtures()
before=read(hist/'binding.json');changed=[];entries={}
mutable=str((R/'review/work_status.json').resolve()).lower()
for e in before['files']:
 if e['path'].lower()==mutable:continue
 z=dict(e)
 if z['path'].lower()==str((R/'review/analyze.py').resolve()).lower():z.update(bytes=(R/'review/analyze.py').stat().st_size,sha256=sha(R/'review/analyze.py'));changed.append(z['path'])
 entries[z['path'].lower()]=z
for q in [R/'review/pre_generation_source_audit.py',*hist.rglob('*')]:
 if q.is_file():entries[str(q.resolve()).lower()]={'path':str(q.resolve()),'bytes':q.stat().st_size,'sha256':sha(q),'role':'pre_generation_source_audit'}
b={**before,'time':datetime.now(timezone.utc).isoformat(),'files':list(entries.values()),'pre_generation_source_revision':2,'excluded_mutable_metadata':['review/work_status.json']}
(R/'binding.json').write_text(json.dumps(b,ensure_ascii=False,indent=2),encoding='utf-8')
for e in b['files']:assert Path(e['path']).stat().st_size==e['bytes'] and sha(e['path'])==e['sha256'],e['path']
out={'state':'PASS','time':datetime.now(timezone.utc).isoformat(),'binding_sha256':sha(R/'binding.json'),'bound_files':len(entries),'all_source_files_fully_checked':True,'changed_code':changed,'reason':'Stream large-file SHA checks to bound audit RAM; exclude mutable work_status from frozen inputs','previous_versions_preserved':str(hist),'generation_calls':0,'optimizer_updates':0,'fixtures':fixture}
(R/'review/pre_generation_source_audit_receipt.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
(R/'review/work_status.json').write_text(json.dumps({'state':'CPU_AND_SOURCE_AUDIT_PASS_PENDING_GPU','time':out['time'],'binding_sha256':out['binding_sha256'],'new_generations':0,'optimizer_updates':0,'old4800_remains_cancelled':True},indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=True),flush=True)

