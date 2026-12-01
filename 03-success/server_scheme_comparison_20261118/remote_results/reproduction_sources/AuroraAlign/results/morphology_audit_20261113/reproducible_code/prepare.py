"""Read-only source preparation; no training, split or true morphology labels consumed."""
import csv,json,hashlib,math
from pathlib import Path
import numpy as np
import cv2
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/morphology_audit_20261113'
DATA=Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/data/真实图片与人工框_150张_20261111')
NEG=Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/data/0')
def savecsv(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def proposals(im):
 a=np.array(im.convert('L'),dtype=np.float32);h,w=a.shape;y,x=np.mgrid[:h,:w];mask=((x-w/2)/(w*.46))**2+((y-h/2)/(h*.46))**2<1
 p=[]
 for frac in [.18,.26,.36]:
  s=max(24,int(min(w,h)*frac))
  for t in range(0,h-s+1,max(12,s//2)):
   for l in range(0,w-s+1,max(12,s//2)):
    m=mask[t:t+s,l:l+s]
    if m.mean()<.85:continue
    v=a[t:t+s,l:l+s][m];lo,hi=np.percentile(v,[10,90]);score=float((hi-lo)*math.sqrt(s)*(1-(v>250).mean()))
    p.append((score,[l,t,l+s,t+s]))
 p.sort(key=lambda x:(-x[0],x[1]));chosen=[]
 for score,b in p:
  cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
  if all((cx-(z[1][0]+z[1][2])/2)**2+(cy-(z[1][1]+z[1][3])/2)**2>(min(w,h)*.13)**2 for z in chosen):chosen.append((score,b))
  if len(chosen)==5:break
 return chosen or [(0,[w//4,h//4,3*w//4,3*h//4])]
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 for d in ['views','raw','morphology_contact_sheets']:(OUT/d).mkdir(exist_ok=True)
 originals=json.loads((DATA/'annotations.json').read_text(encoding='utf-8-sig'))['images'];sources=[]
 for a in originals:sources.append((DATA/a['image'],a['box_xyxy'],a['image_id'],'provided_box',a['image_sha256']))
 neg=sorted(p for p in NEG.iterdir()if p.suffix.lower()in ['.jpg','.jpeg','.png','.bmp'])
 assert len(originals)==150 and len(neg)==204
 for p in neg:sources.append((p,None,p.stem,'generated_proposal',''))
 rows=[];props=[]
 for path,box,original_id,origin,expected in sources:
  sha=hashlib.sha256(path.read_bytes()).hexdigest()
  if expected and expected!=sha:raise ValueError('Source hash mismatch')
  rid='R'+hashlib.sha256((sha+origin).encode()).hexdigest()[:14]
  with Image.open(path)as src:
   im=src.convert('RGB');w,h=im.size
   if box is None:
    pp=proposals(im);box=pp[0][1]
    for rank,(s,b)in enumerate(pp):props.append(dict(region_id=rid,rank=rank+1,score=s,box_xyxy=json.dumps(b),selected=rank==0))
   b=list(map(float,box));valid=all(math.isfinite(v)for v in b)and 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h
   if not valid:raise ValueError('Original box invalid: '+original_id)
   bw=b[2]-b[0];bh=b[3]-b[1];cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
   desired=[cx-bw*.75,cy-bh*.75,cx+bw*.75,cy+bh*.75]
   context=[max(0,math.floor(desired[0])),max(0,math.floor(desired[1])),min(w,math.ceil(desired[2])),min(h,math.ceil(desired[3]))]
   integer=[math.floor(b[0]),math.floor(b[1]),math.ceil(b[2]),math.ceil(b[3])]
   target=im.crop(integer);ctx=im.crop(context);v=np.array(target.convert('L'));contrast=float(np.percentile(v,90)-np.percentile(v,10))
   full=im.copy();ImageDraw.Draw(full).rectangle(b,outline='red',width=2)
   for name,image in [('full_boxed',full),('target',target),('context',ctx)]:image.save(OUT/'views'/f'{rid}_{name}.png')
   rows.append(dict(region_id=rid,image_id=original_id,original_filename=path.name,original_image=str(path),image_sha256=sha,source_origin=origin,width=w,height=h,box_xyxy=b,integer_crop_xyxy=integer,context_xyxy=context,context_scale=1.5,context_clipped=any(desired[i]<0 for i in [0,1])or desired[2]>w or desired[3]>h,box_out_of_bounds=False,small_target=min(bw,bh)<24 or bw*bh/(w*h)<.002,p90_p10_contrast=contrast,low_contrast=contrast<25,target_path=str(OUT/'views'/f'{rid}_target.png'),context_path=str(OUT/'views'/f'{rid}_context.png'),full_boxed_path=str(OUT/'views'/f'{rid}_full_boxed.png')))
 # Fixed balanced source sampling is only for pilot coverage, never passed to the VLM.
 pos=sorted((r for r in rows if r['source_origin']=='provided_box'),key=lambda r:r['region_id']);non=sorted((r for r in rows if r['source_origin']=='generated_proposal'),key=lambda r:r['region_id'])
 pilot=[r['region_id']for r in pos[:10]+non[:10]]
 (OUT/'regions.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8');(OUT/'pilot_ids.json').write_text(json.dumps(pilot),encoding='utf-8');savecsv(OUT/'region_manifest.csv',rows);savecsv(OUT/'negative_proposals.csv',props)
 print('Prepared',len(rows),'regions; pilot',len(pilot),'context expansion = 1.5x width and height',flush=True)
if __name__=='__main__':main()
