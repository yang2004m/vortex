import json,sys,hashlib
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8');o=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
b=Path('D:/classification/MD知识单组B1200步实验_20261026')
t=read(b/'data/train.json')['records'];d=read(b/'data/development_labels.json');d=d['records'] if isinstance(d,dict) and 'records' in d else d
print('devtype',type(d),list(d)[:5] if isinstance(d,dict) else list(d[0]))
td={x for r in t for x in r.get('dates',[])};dd={x for r in d for x in r.get('dates',[])}
print('date_counts',len(td),len(dd),'intersection',len(td&dd))
r=read(b/'protocol.json');print('protocol_data',json.dumps({k:v for k,v in r.items() if any(s in k for s in ['data','split','annotation','input'])},ensure_ascii=False)[:4000])
for root in ['领域文本长程预算对照_20261024','领域文本三组2400步对照_20261025','新标注真实极光迁移_20261023']:
 base=Path('D:/classification')/root
 p=base/'results/summary.json'
 if p.exists():
  s=read(p);print('\n',root,'endpoint',json.dumps(s.get('endpoint'),ensure_ascii=False)[:3000])
v={}
for p in [b/'code/runtime.py',Path('D:/classification/教师接口试测_20261023/.venv/Lib/site-packages/transformers/models/qwen3_vl/modeling_qwen3_vl.py'),Path('C:/Users/DeepLearningGroup/Desktop/classification/qwen_bridge_controls_20261026/code/adapter_policy.py')]:v[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
(o/'source_code_sha.json').write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
