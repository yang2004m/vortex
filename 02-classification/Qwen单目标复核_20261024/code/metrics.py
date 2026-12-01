import json,math,re

def parse(raw,w,h,repair=False):
 text=raw.strip();changed=False
 if repair:
  m=re.fullmatch(r'```(?:json)?\s*(.*?)\s*```',text,re.S|re.I)
  if m:text=m.group(1).strip();changed=True
 try:q=json.loads(text)
 except Exception:return {'boxes':[],'json_ok':False,'schema_ok':False,'invalid_boxes':0,'format_repaired':changed}
 if repair and isinstance(q,list) and len(q)==4 and all(isinstance(t,(int,float)) and not isinstance(t,bool) for t in q):q=[q];changed=True
 if not isinstance(q,list):return {'boxes':[],'json_ok':True,'schema_ok':False,'invalid_boxes':0,'format_repaired':changed}
 boxes=[];invalid=0
 for b in q:
  if not (isinstance(b,list) and len(b)==4 and all(isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x) for x in b) and 0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000):invalid+=1;continue
  boxes.append([b[0]*w/1000,b[1]*h/1000,b[2]*w/1000,b[3]*h/1000])
 return {'boxes':boxes,'json_ok':True,'schema_ok':invalid==0,'invalid_boxes':invalid,'format_repaired':changed}

def iou(a,b):
 inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
 return inter/u if u>0 else 0.

def match(pred,gt,threshold=.5):
 pairs=sorted([(iou(p,g),i,j) for i,p in enumerate(pred) for j,g in enumerate(gt)],key=lambda x:(-x[0],x[1],x[2]));seen_p=set();seen_g=set();hits=[]
 for v,i,j in pairs:
  if v>threshold and i not in seen_p and j not in seen_g:seen_p.add(i);seen_g.add(j);hits.append({'prediction':i,'gt':j,'iou':v})
 tp=len(hits);return {'tp':tp,'fp':len(pred)-tp,'fn':len(gt)-tp,'matches':hits,'missed_gt':[j for j in range(len(gt)) if j not in seen_g],'unmatched_pred':[i for i in range(len(pred)) if i not in seen_p]}

def aggregate(rows):
 tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows);gt=tp+fn
 return {'images':len(rows),'tp':tp,'fp':fp,'fn':fn,'gt':gt,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/gt if gt else None,'f1':2*tp/(2*tp+fp+fn) if gt else None}

def tests():
 assert match([[0,0,2,1]],[[0,0,1,1]],.5)['tp']==0
 assert match([[0,0,1,1],[0,0,1,1]],[[0,0,1,1]],.5)['fp']==1
 assert match([],[[0,0,1,1]],.5)['fn']==1
 assert aggregate([match([],[])])['f1'] is None
 assert not parse('[[true,0,1,1]]',440,440)['schema_ok']
 assert not parse('[[0,0,NaN,1]]',440,440)['schema_ok']
 assert parse('[]',440,440)['schema_ok'] and parse('[]',440,440)['boxes']==[]
 assert not parse('[0,0,1000,1000]',440,440)['schema_ok']
 assert len(parse('[0,0,1000,1000]',440,440,True)['boxes'])==1
 assert match([[0,0,2,2],[3,3,4,4]],[[0,0,2,2],[3,3,4,4]])['tp']==2
 return {'meaningful_metric_tests':10,'pass':True,'strict_IoU_boundary':True,'negative_F1_recall_null':True}
