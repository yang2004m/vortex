import csv,json,hashlib,sqlite3,statistics,sys
from collections import Counter
from pathlib import Path
import numpy as np
OUT=Path(__file__).resolve().parent;WS=OUT.parents[2];B=Path('D:/classification/MD知识单组B1200步实验_20261026')
sys.stdout.reconfigure(encoding='utf-8')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
facts={};preds={}
for step in [0,1200]:
 files=sorted((B/f'results/predictions/step_{step:04d}/B_knowledge').glob('*.json')); decoded=[(p,read(p)) for p in files]
 extras=[p.name for p,r in decoded if not isinstance(r,dict) or 'parsed' not in r]
 rows=[r for p,r in decoded if isinstance(r,dict) and 'parsed' in r];preds[step]=rows
 assert len(rows)==46, (step,len(rows),extras)
 facts[f'B_step{step}_metadata_files']=extras
 stats={'images':len(rows),'predicted_boxes':sum(len(r['parsed']['boxes']) for r in rows),'empty_outputs':sum(not r['parsed']['boxes'] for r in rows),'json_ok':sum(r['parsed']['json_ok'] for r in rows),'schema_ok':sum(r['parsed']['schema_ok'] for r in rows),'invalid_box_items':sum(r['parsed']['invalid_boxes'] for r in rows),'cap_hit':sum(r['cap_hit'] for r in rows),'wall_stop':sum(r['wall_stop'] for r in rows),'flat4_finite_valid_output':0,'raw_output_shapes':Counter()}
 for r in rows:
  try:
   value=json.loads(r['raw_output']);stats['raw_output_shapes'][('flat4' if isinstance(value,list) and len(value)==4 and all(isinstance(x,(int,float)) for x in value) else 'box_list' if isinstance(value,list) else type(value).__name__)]+=1
   if isinstance(value,list) and len(value)==4 and all(isinstance(x,(int,float)) and not isinstance(x,bool) and np.isfinite(x) for x in value) and 0<=value[0]<value[2]<=1000 and 0<=value[1]<value[3]<=1000:stats['flat4_finite_valid_output']+=1
  except Exception:stats['raw_output_shapes']['not_full_json']+=1
 stats['raw_output_shapes']=dict(stats['raw_output_shapes']);facts[f'B_step{step}']=stats
train=read(B/'data/train.json')['records'];dev=read(B/'data/development_labels.json')
if isinstance(dev,dict):dev=dev.get('records',dev.get('images',[]))
facts['B_training_dataset']={'images':len(train),'negative_images':sum(not r['boxes'] for r in train),'box_counts':dict(Counter(len(r['boxes']) for r in train)),'dates':len(set(d for r in train for d in r.get('dates',[]))),'annotation_origins':dict(Counter(r.get('annotation_origin') for r in train)),'image_presentations_at1200effective_batch4':4800,'mean_presentations_per_image':4800/len(train)}
boxstats={}
for label,rs in [('train275',train),('dev46',dev)]:
 boxes=[b for r in rs for b in r.get('boxes',[])];widths=np.array([b[2]-b[0] for b in boxes]);heights=np.array([b[3]-b[1] for b in boxes]);areas=widths*heights
 boxstats[label]={'images':len(rs),'boxes':len(boxes),'width_quantiles':np.quantile(widths,[.1,.5,.9]).tolist(),'height_quantiles':np.quantile(heights,[.1,.5,.9]).tolist(),'area_fraction_median':float(np.median(areas/440**2)),'box_min_side_below_32px_fraction':float((np.minimum(widths,heights)<32).mean()),'merged_token_min_side_below1_at448_fraction':float((np.minimum(widths,heights)*448/440/32<1).mean())}
facts['box_scale']=boxstats
with (B/'results/训练损失.csv').open(encoding='utf-8-sig') as f:loss=list(csv.DictReader(f))
facts['B_training_measured']={'updates':len(loss),'median_step_seconds':statistics.median(float(x['seconds']) for x in loss),'sum_logged_step_hours':sum(float(x['seconds']) for x in loss)/3600,'median_input_tokens_across4images':statistics.median(int(x['input_tokens']) for x in loss),'median_supervised_tokens_across4images':statistics.median(int(x['supervised_tokens']) for x in loss)}
for path,kind in [(Path('D:/classification/双模型人工审核标注_20261024/state/annotations.sqlite3'),'accepted321'),(Path('D:/classification/框与理由标注_20261026/state/annotations.sqlite3'),'reason_drafts')]:
 c=sqlite3.connect(path.as_uri()+'?mode=ro',uri=True);c.execute('PRAGMA query_only=ON')
 if kind=='accepted321':rs=[json.loads(r[0]) for r in c.execute('SELECT r.annotation_json FROM revisions r JOIN current c ON r.image_id=c.image_id AND r.revision=c.revision')]
 else:rs=[json.loads(r[0]) for r in c.execute('SELECT r.payload FROM revisions r JOIN (SELECT annotator,image_id,MAX(revision) AS rev FROM revisions GROUP BY annotator,image_id) m ON r.annotator=m.annotator AND r.image_id=m.image_id AND r.revision=m.rev')]
 c.close();facts[kind]={'source':str(path),'records':len(rs),'statuses':dict(Counter(r.get('status') for r in rs)),'note':'user confirmed possible missing targets; old full_image_reviewed/whole_image_checked is not exhaustive object completeness'}
 if kind=='accepted321':facts[kind]['boxes']=sum(len(r.get('boxes',[])) for r in rs)
 else:facts[kind]['region_decisions']=dict(Counter(b.get('judgment') for r in rs for b in r.get('regions',[])))
facts['sources']={str(p):sha(p) for p in [B/'protocol.json',B/'results/summary.json',B/'results/训练损失.csv',B/'code/formats.py',B/'code/runtime.py',B/'data/train.json',B/'data/development_labels.json',WS/'B1200人工审查汇总_20261027/人工审查汇总.json',Path('D:/classification/教师接口试测_20261023/assets/qwen3_vl_4b/config.json')]}
write(OUT/'verified_local_facts.json',facts);print(json.dumps(facts,ensure_ascii=False,indent=2))
compact=read(OUT/'local_compact.json')
overview=[]
for x in compact:
 overview.append({'root':x['root'],'training_settings':{k:(x.get('training') or {}).get(k) for k in ['updates_each','total_formal_updates','effective_batch','lr','task_mix']},'summary_files':x['summaries'],'status_files':x['statuses']})
write(OUT/'historical_result_overview.json',overview)
