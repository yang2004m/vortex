import json,hashlib,sys,re
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8');o=Path(__file__).resolve().parent
r=json.loads((o/'research_completion_receipt.json').read_text(encoding='utf-8'))
for n,v in r['files'].items():
 p=o/n;assert p.is_file(),n
 assert hashlib.sha256(p.read_bytes()).hexdigest()==v['sha256'],n
for p in o.glob('*.json'):json.loads(p.read_text(encoding='utf-8-sig'))
f=json.loads((o/'verified_local_facts.json').read_text(encoding='utf-8'))
assert f['B_step0']['images']==f['B_step1200']['images']==46
assert f['B_step0']['flat4_finite_valid_output']==28
assert f['B_step1200']['predicted_boxes']==48
assert f['B_split_audit']['date_intersection']==0
assert r['new_model_forwards']==r['new_optimizer_updates']==0
assert len(json.loads((o/'literature_evidence.json').read_text(encoding='utf-8')))==22
report=(o/'Qwen极光定位_研究与实施方案.md').read_text(encoding='utf-8')
assert report.count('```')%2==0
result={'status':'PASS','bound_output_files_verified':len(r['files']),'primary_research_items':22,'new_model_forwards':0,'new_optimizer_updates':0,'source_experiments_modified':False}
(o/'bundle_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result,ensure_ascii=False))
