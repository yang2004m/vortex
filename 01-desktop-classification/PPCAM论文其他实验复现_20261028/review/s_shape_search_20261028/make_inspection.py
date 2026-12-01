import json,hashlib
from pathlib import Path
from PIL import Image,ImageDraw
OUT=Path(__file__).resolve().parent
rs=json.loads((OUT/'single_box_inventory.json').read_text(encoding='utf-8'))
ids=[1,20,28,62,75,112,130,132,157,165,177,185,186,215,252,271]
records=[]
for n in ids:
 r=rs[n-1];p=Path(r['clean_image_path']);data=p.read_bytes();assert hashlib.sha256(data).hexdigest()==r['image_sha256']
 im=Image.open(p).convert('RGB');assert im.size==(r['width'],r['height'])
 box=[r['boxes'][0][k] for k in ['x1','y1','x2','y2']]
 marked=im.copy();ImageDraw.Draw(marked).rectangle(box,outline='#ffad35',width=2)
 cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2;side=max(90,box[2]-box[0]+40,box[3]-box[1]+40)
 region=[int(max(0,cx-side/2)),int(max(0,cy-side/2)),int(min(440,cx+side/2)),int(min(440,cy+side/2))]
 crop=im.crop(region).resize((320,320))
 canvas=Image.new('RGB',(1210,485),'#151515');canvas.paste(im,(0,25));canvas.paste(marked,(445,25));canvas.paste(crop,(890,25))
 d=ImageDraw.Draw(canvas);d.text((5,5),f"{r['screen_id']} {r['filename']} | RAW / EXISTING HUMAN BOX / CONTEXT CROP",fill='white')
 d.text((5,467),f"{r['annotation_origin']} | box {box} | rev {r['revision']} | {r.get('localization_id') or 'no saved localization output'}",fill='white')
 canvas.save(OUT/f"inspect_{r['screen_id']}.jpg",quality=96)
 r['inspection_context_xyxy']=region;records.append(r)
(OUT/'inspection_records.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
