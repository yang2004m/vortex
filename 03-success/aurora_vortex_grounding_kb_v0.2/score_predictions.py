"""Known-target localization diagnostics only. Not exhaustive detection recall or AP."""
import json,argparse,math
from pathlib import Path
def iou(a,b):
 w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]));inter=w*h
 return inter/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)
def evaluate(truth,pred):
 ids={x['image_id']for x in truth};groups={k:[]for k in ids}
 for p in pred:
  if p['image_id']not in ids:raise ValueError('Unknown image_id')
  b=p['box_xyxy'];score=p['score']
  if len(b)!=4 or not all(math.isfinite(v)for v in b)or not(b[0]<b[2]and b[1]<b[3])or not math.isfinite(score):raise ValueError('Invalid prediction')
  groups[p['image_id']].append(p)
 out=[]
 for t in truth:
  g=sorted(groups[t['image_id']],key=lambda p:p['score'],reverse=True)
  for p in g:
   b=p['box_xyxy']
   if not(0<=b[0]<b[2]<=t['width']and 0<=b[1]<b[3]<=t['height']):raise ValueError('Prediction outside image')
  values=[iou(t['box_xyxy'],p['box_xyxy'])for p in g]
  out.append({'image_id':t['image_id'],'top1_iou':values[0]if values else 0.,'best_top5_iou':max(values[:5],default=0.),'prediction_count':len(g)})
 n=len(out)
 return {'metric_scope':'human-confirmed known targets only; incomplete annotations; not AP or exhaustive detection recall','n':n,'mean_top1_iou':sum(x['top1_iou']for x in out)/n if n else None,'known_target_hit_at_05_top1':sum(x['top1_iou']>=.5 for x in out)/n if n else None,'known_target_hit_at_075_top1':sum(x['top1_iou']>=.75 for x in out)/n if n else None,'known_target_hit_at_05_top5':sum(x['best_top5_iou']>=.5 for x in out)/n if n else None,'per_image':out}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--annotations',type=Path);p.add_argument('--predictions',type=Path);p.add_argument('--output',type=Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:
  assert iou([0,0,10,10],[0,0,10,10])==1
  assert iou([0,0,10,10],[11,11,20,20])==0
  t=[dict(image_id='test',box_xyxy=[0,0,10,10],width=20,height=20)]
  assert evaluate(t,[])['mean_top1_iou']==0
  assert evaluate(t,[dict(image_id='test',box_xyxy=[0,0,10,10],score=1)])['known_target_hit_at_05_top1']==1
  try:evaluate(t,[dict(image_id='test',box_xyxy=[0,0,30,30],score=1)])
  except ValueError:pass
  else:raise AssertionError('Out-of-bounds prediction accepted')
  print('Synthetic evaluator self-tests passed; these are not model experiment results.')
 else:
  if not(a.annotations and a.predictions and a.output):p.error('annotations, predictions and output required')
  t=json.loads(a.annotations.read_text(encoding='utf-8-sig'))['images'];pred=json.loads(a.predictions.read_text(encoding='utf-8-sig'));a.output.write_text(json.dumps(evaluate(t,pred),ensure_ascii=False,indent=2),encoding='utf-8')
