from pathlib import Path
import json,collections
ROOT=Path(__file__).resolve().parents[2]
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
def show(name,p):
    v=read(p)
    print(name,str(p))
    if isinstance(v,dict):
        print('KEYS',list(v))
        for k in ['images','models','models_data','records']:
            if k in v and isinstance(v[k],list):print(k,len(v[k]),str(v[k][0])[:1800])
    else:print('LIST',len(v),str(v[0])[:1800])
    return v
old=ROOT/'Qwen视觉解冻加速_20261105/review/100图冻结解冻对照_20261106_0600'
new=ROOT/'新正类50图全模型审查_20261106_0936/review'
for tag,p in [('old',old),('new',new)]:
    show(tag,p/'review_data.json')
    anns=[read(f) for f in (p/'state/current').glob('*.json')]
    print('ANNOTATIONS',len(anns),collections.Counter(str(x.get('status')) for x in anns),str(anns[0])[:2400])
pos=ROOT/'Qwen视觉解冻加速_20261105/review/100张人工确认框_F1评估_20261106_082553_355922'
show('saved100',pos/'saved_final_predictions.json')
neg=ROOT/'负类204图全模型评估_20261106_0836'
show('negative_manifest',neg/'negative_manifest.json')
show('new_predictions',new/'data/predictions.json') if (new/'data/predictions.json').exists() else print('NEW_FILES',[str(x.relative_to(new)) for x in (new/'data').glob('*')][:10])
print('ROOT',ROOT)
