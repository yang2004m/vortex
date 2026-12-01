from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent
pool=Path(json.loads((ROOT/'latest_pool.json').read_text(encoding='utf-8-sig'))['output'])
rows=[r for r in json.loads((pool/'expanded_parent_manifest.json').read_text(encoding='utf-8'))['records'] if r['proposed_split']=='train']
sheet=Image.new('RGB',(1250,5*280),(20,28,37));font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14);d=ImageDraw.Draw(sheet)
for i,r in enumerate(rows):
    im=Image.open(r['image_path']).convert('RGB').crop(r['xyxy']);im.thumbnail((230,230))
    # Magnification for visual tracing only; source pixels are not copied into synthetic outputs.
    scale=min(230/im.width,230/im.height);im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.BICUBIC)
    x=i%5*250;y=i//5*280;sheet.paste(im,(x+(250-im.width)//2,y+30+(230-im.height)//2))
    d.text((x+5,y+5),f'{i+1:02d} {r["filename"]}',font=font,fill='white')
sheet.save(pool/'training_crops_magnified.png')
print(pool/'training_crops_magnified.png')
