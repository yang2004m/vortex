"""Eight portable CPU input examples only; no model class is loaded or called."""
from pathlib import Path
import json,shutil,sys
TOP=Path(__file__).resolve().parent;PACK=TOP/'aurora_cloud';QA=TOP/'qa_runtime'
assert not QA.exists();(QA/'code').mkdir(parents=True)
for folder in ['data/source','data/images','data/region_views','tmp','cache/hf','cache/torch']:(QA/folder).mkdir(parents=True)
for name in ['shared.py','runtime.py']:shutil.copyfile(PACK/'code'/name,QA/'code'/name)
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
p=read(PACK/'protocol.template.json');p.update(production_root=str(QA),runtime_python=sys.executable,
    model_path='D:/classification/教师接口试测_20261023/assets/qwen3_vl_4b',dependency_root=str(PACK/'deps'))
(QA/'protocol.json').write_text(json.dumps(p,ensure_ascii=False),encoding='utf-8')
for name in ['knowledge.md']:shutil.copyfile(PACK/'data/source'/name,QA/'data/source'/name)
tasks=read(PACK/'data/tasks.json')['tasks'];records={r['id']:r for r in read(PACK/'data/train.json')['records']}
ref=read(PACK/'data/input_manifest.json');maps={a:{x['task_id']:x for x in rows} for a,rows in ref['arms'].items()}
maximum=read(PACK/'provenance/windows_cpu_preflight.json')['maxima']['K2']['task_id']
selected=[next(t for t in tasks if t['kind']=='global'),next(t for t in tasks if t['task_id']==maximum)]
for t in selected:
    for rel in [v['path'] for v in t['views']] if t['kind']=='region' else [records[t['image_id']]['path']]:
        shutil.copyfile(PACK/rel,QA/rel)
sys.path.insert(0,str(QA/'code'))
import runtime
proc=runtime.processor();count=0
for task in selected:
    for arm in ['K0','K1','K2']:
        e=runtime.prepare_task(proc,task,records,arm)
        expected={k:v for k,v in maps[arm][task['task_id']].items() if k not in ['task_id','kind','image_id']}
        assert e['metadata']==expected,(task['task_id'],arm)
        count+=1
dev=read(PACK/'data/development_labels.json')['records'][0];shutil.copyfile(PACK/dev['path'],QA/dev['path'])
task={'kind':'global','image_id':dev['id'],'task_id':dev['id'],
    'primary_target':json.dumps(sorted([[round(b[0]*1000/dev['width']),round(b[1]*1000/dev['height']),round(b[2]*1000/dev['width']),round(b[3]*1000/dev['height'])] for b in dev['boxes']]),separators=(',',':')),
    'aux_by_arm':{'K0':''}}
expected=next(r for r in ref['development'] if r['id']==dev['id'])
for supervised,name in [(True,'loss'),(False,'generation')]:
    e=runtime.prepare_task(proc,task,{dev['id']:dev},'K0',supervised)
    assert e['metadata']==expected[name];count+=1
result={'state':'PASS','scope':'Windows local CPU-only portable input test, not Linux/4090 validation',
    'examples':count,'global_and_maximum_region_all_three_arms':True,'development_loss_and_generation_inputs':True,
    'exact_frozen_input_metadata_matches':True,'model_forwards':0,'optimizer_updates':0,'generation_calls':0}
(TOP/'portable_cpu_check.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
print(json.dumps(result))
