from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
p=R/'review/conditional_extension_source_binding.json'
p.write_text(json.dumps({'scope':'New human-authorized conditional follow-on rule, separate from unchanged frozen current training','files':[{'path':n,'sha256':sha(R/n)} for n in ('review/conditional_extension_authorization.json','review/decide_extension.py','review/record_conditional_authorization.py')],'fixtures':json.loads((R/'review/conditional_extension_fixture_tests.json').read_text(encoding='utf-8-sig'))},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'state':'PASS','rule_binding_sha256':sha(p),'frozen_current_binding_sha256':sha(R/'binding.json')}))
