from pathlib import Path
import os,sys,json,csv,hashlib,math,re,traceback,collections,time
ROOT=Path(__file__).resolve().parent.parent
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def tensorsha(t):
 t=t.detach().cpu().contiguous();h=hashlib.sha256();h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.view(torch.uint8).numpy().tobytes());return h.hexdigest()
def statesha(s):
 h=hashlib.sha256()
 for n in sorted(s):h.update(n.encode());h.update(tensorsha(s[n]).encode())
 return h.hexdigest()
def csvout(path,rows):
 if not rows:return
 with Path(path).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def parse(text,r,repair=False):
 s=text.strip();adjust=[]
 if repair and s.startswith('```'):s=re.sub(r'^```(?:json)?\s*|\s*```$','',s).strip();adjust.append('code_fence')
 try:b=json.loads(s)
 except Exception:return [],['invalid_json'],adjust
 num=lambda x:isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
 if repair and isinstance(b,list) and len(b)==4 and all(num(x) for x in b):b=[b];adjust.append('single_box_wrap')
 if not isinstance(b,list):return [],['top_level'],adjust
 pred=[];errors=[]
 for j,v in enumerate(b):
  if not isinstance(v,list) or len(v)!=4 or not all(num(x) for x in v) or not (0<=v[0]<v[2]<=1000 and 0<=v[1]<v[3]<=1000):errors.append(j);continue
  pred.append([v[0]*r['width']/1000,v[1]*r['height']/1000,v[2]*r['width']/1000,v[3]*r['height']/1000])
 return pred,errors,adjust
def iou(a,b):
 area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area;return area/u if u>0 else 0
def match(pred,gt,thr=.5):
 mat=[[iou(a,b) for b in gt] for a in pred];pairs=sorted([(v,i,j) for i,row in enumerate(mat) for j,v in enumerate(row)],key=lambda t:(-t[0],t[1],t[2]));pi=set();gi=set();hits=[]
 for v,i,j in pairs:
  if v<=thr:break
  if i not in pi and j not in gi:pi.add(i);gi.add(j);hits.append({'prediction_index':i,'gt_index':j,'iou':v})
 return {'tp':len(hits),'fp':len(pred)-len(hits),'fn':len(gt)-len(hits),'matches':hits,'fp_prediction_indices':[i for i in range(len(pred)) if i not in pi],'fn_gt_indices':[j for j in range(len(gt)) if j not in gi],'iou_matrix':mat}
def pooled(rows):
 tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows);return {'images':len(rows),'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else None,'f1':2*tp/(2*tp+fp+fn) if tp+fn else None}
