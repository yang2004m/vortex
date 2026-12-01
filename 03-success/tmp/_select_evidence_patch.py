import json, re
from pathlib import Path
from PIL import Image,ImageDraw,ImageOps
out=Path('qwen_evidence_dual_activation_20261118')
root=next(Path('data').glob('*/*evidence_v2'))
r=[]
pat=r'回卷|绕.*暗|旋卷|螺旋|卷绕'
for group in (root/'train',root/'val'):
 for f in group.glob('*/*.json'):
  if f.stem.endswith('_review'):continue
  a=json.loads(f.read_text(encoding='utf-8-sig'))
  if not a.get('model_regions'):continue
  p=root.parent/'image'/group.name/f.parent.name/a.get('image_file','')
  if not p.is_file():continue
  for region in a['model_regions']:
   d=region.get('description_zh','')
   e=region.get('explanation_zh','')
   if not d or not e:continue
   if '非涡旋' in e or not re.search(r'支持.*涡旋|判.*涡旋|符合.*涡旋|倾向.*涡旋|绕同一|围绕同一|同一暗',e):continue
   score=3*len(re.findall(pat,d))+len(re.findall(pat,e))
   if score:
    r.append((score,dict(annotation=str(f.resolve()),image=str(p.resolve()),region_id=region['region_id'],box=region['bbox_xyxy_pixels'],description=d,explanation=e)))
r.sort(key=lambda x:-x[0])
seen=set()
samples=[]
for _,item in r:
 date=re.search(r'N(\d{8})G',item['image']).group(1)
 if date in seen:continue
 seen.add(date)
 samples.append(item)
 if len(samples)==18:break
s=Image.new('RGB',(990,630),'#20242a')
draw=ImageDraw.Draw(s)
for i,x in enumerate(samples):
 with Image.open(x['image']) as im:
  crop=im.crop(x['box']).convert('RGB')
  px,py=i%6*165,i//6*210
  draw.text((px+6,py+4),f'{i} {Path(x["image"]).stem[-15:]}',fill='white')
  s.paste(ImageOps.contain(crop,(150,175)),(px+5,py+25))
s.save(out/'selection.png')
(out/'selection.json').write_text(json.dumps(samples,ensure_ascii=False,indent=2),encoding='utf-8')

