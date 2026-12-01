"""File organization and view rendering ONLY. No model, embedding or shape classifier."""
import json,hashlib,math,csv
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/codex_native_vision_20261113';OLD=ROOT/'results/morphology_audit_20261113'
def main():
 OUT.mkdir(exist_ok=True)
 for d in ['sheets','views','decisions']:(OUT/d).mkdir(exist_ok=True)
 # Only source image paths and geometry are read; old labels, features, evidence and pair judgments are NOT loaded.
 regions=json.loads((OLD/'regions.json').read_text(encoding='utf-8'))
 for i,r in enumerate(regions):r['native_id']=f'NV{i+1:04d}'
 pilot=[regions[i]for i in [0,8,16,24,32,40,48,56,64,72,80,88,96,104,112,120,128,136,144,149]]
 ordered=pilot+[r for r in regions if r not in pilot]
 (OUT/'native_manifest.json').write_text(json.dumps(regions,ensure_ascii=False,indent=2),encoding='utf-8');(OUT/'view_order.json').write_text(json.dumps([r['native_id']for r in ordered]),encoding='utf-8')
 (OUT/'pilot_ids.json').write_text(json.dumps([r['native_id']for r in pilot]),encoding='utf-8')
 for page in range((len(ordered)+4)//5):
  canvas=Image.new('RGB',(1500,5*290),'#ededed');draw=ImageDraw.Draw(canvas)
  for row,r in enumerate(ordered[page*5:(page+1)*5]):
   with Image.open(r['original_image'])as src:
    im=src.convert('RGB');assert hashlib.sha256(Path(r['original_image']).read_bytes()).hexdigest()==r['image_sha256']
    full=im.copy();ImageDraw.Draw(full).rectangle(r['box_xyxy'],outline='red',width=2)
    views=[('target',im.crop(r['integer_crop_xyxy'])),('context',im.crop(r['context_xyxy'])),('full',full)]
    for col,(name,v)in enumerate(views):
     v.save(OUT/'views'/f"{r['native_id']}_{name}.png");t=ImageOps.contain(v,(480,250));canvas.paste(t,(col*500+(480-t.width)//2,row*290));draw.text((col*500+10,row*290+254),r['native_id']+'  '+name,fill='black')
  canvas.save(OUT/'sheets'/f'native_{page+1:03d}.jpg',quality=95)
 print('Rendered',len(ordered),'blind ID triplets; first four sheets are the 20-image provided-box pilot.')
if __name__=='__main__':main()
