"""CPU descriptive counts; no localization scoring or correctness labels."""
import json,sys,csv,hashlib,math
from pathlib import Path
from collections import Counter
sys.stdout.reconfigure(encoding='utf-8');o=Path(__file__).resolve().parent
b=Path('D:/classification/MD知识单组B1200步实验_20261026')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
train=read(b/'data/train.json')['records'];dev=read(b/'data/development_labels.json')['records']
pred={r['id']:r for p in (b/'results/predictions/step_1200/B_knowledge').glob('*.json') if (r:=read(p)).get('parsed') is not None}
assert len(pred)==len(dev)==46
rows=[]
for r in dev:
 p=pred[r['id']];assert p['image_sha256']==r['sha256']
 rows.append({'id':r['id'],'filename':r['filename'],'annotation_status':r['status'],'reference_box_count':len(r['boxes']),'prediction_box_count':len(p['parsed']['boxes']),'raw_output':p['raw_output']})
with (o/'dev_reference_prediction_counts.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
joint=Counter((r['reference_box_count'],r['prediction_box_count']) for r in rows)
facts={'scope':'descriptive counts only; references may be incomplete; zero new model use/F1/correctness labels',
 'train_images':len(train),'train_reference_empty_images':sum(not r['boxes'] for r in train),'train_reference_empty_fraction':sum(not r['boxes'] for r in train)/len(train),
 'development_images':len(dev),'development_reference_box_count_histogram':dict(Counter(r['reference_box_count'] for r in rows)),
 'development_prediction_box_count_histogram':dict(Counter(r['prediction_box_count'] for r in rows)),
 'reference_prediction_count_joint':[{'reference_boxes':k[0],'predicted_boxes':k[1],'images':v} for k,v in sorted(joint.items())],
 'reference_empty_images':[r for r in rows if r['reference_box_count']==0],
 'no_localization_precision_recall_or_F1_computed':True,
 'analytic_geometry_examples_not_model_results':{'same_50px_square_shift_both_axes':{str(d):((50-d)**2)/(5000-(50-d)**2) for d in [5,10,15]},'centered_0.7_side_scale_IoU':0.7**2,'max_diagonal_each_axis_shift_for_IoU_ge_0p5':50*(1-math.sqrt(2/3))},
 'sources_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [b/'data/train.json',b/'data/development_labels.json',b/'protocol.json']}}
(o/'descriptive_diagnostics.json').write_text(json.dumps(facts,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(facts,ensure_ascii=False,indent=2))
