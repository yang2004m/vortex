from pathlib import Path
from collections import Counter
from zipfile import ZipFile
import json,xml.etree.ElementTree as ET
from PIL import Image,ImageOps,ImageDraw,ImageFont
R=Path(__file__).resolve().parent;SOURCE=R.parents[2]/'PPT画图'
OUT=R/'reference_style_review';OUT.mkdir(exist_ok=True)
NS={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
rows=[];thumbs=[]
for p in sorted(SOURCE.glob('*.pptx')):
    with ZipFile(p) as z:
        slides=[n for n in z.namelist() if n.startswith('ppt/slides/slide') and n.endswith('.xml')]
        slides.sort(key=lambda n:int(Path(n).stem[5:]));texts=[];colors=Counter();fonts=Counter();descriptions=[]
        for n in slides:
            root=ET.fromstring(z.read(n));tt=[v.text for v in root.findall('.//a:t',NS) if v.text]
            texts.extend(tt)
            colors.update(v.get('val') for v in root.findall('.//a:srgbClr',NS))
            fonts.update(v.get('typeface') for v in root.findall('.//a:latin',NS))
            descriptions.append(dict(slide=int(Path(n).stem[5:]),text=' | '.join(tt)[:180]))
        thumbnail=next((n for n in z.namelist() if n.startswith('docProps/thumbnail.')),None)
        if thumbnail:
            dest=OUT/(p.stem+Path(thumbnail).suffix);dest.write_bytes(z.read(thumbnail));thumbs.append((p.stem,dest))
        row=dict(file=p.name,slides=len(slides),preview=thumbnail,top_colors=colors.most_common(10),top_fonts=fonts.most_common(5),slides_text=descriptions)
        rows.append(row)
        print(json.dumps({k:v for k,v in row.items() if k!='slides_text'},ensure_ascii=False))
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18)
for part in range(0,len(thumbs),8):
    batch=thumbs[part:part+8];sheet=Image.new('RGB',(1600,1000),'#e8edf1');d=ImageDraw.Draw(sheet)
    for i,(label,p) in enumerate(batch):
        x=(i%4)*400;y=(i//4)*500
        with Image.open(p) as im:im=ImageOps.contain(im.convert('RGB'),(390,445));sheet.paste(im,(x+(400-im.width)//2,y+35))
        d.text((x+10,y+8),label,font=font,fill='black')
    sheet.save(OUT/f'contact_{part//8+1}.jpg',quality=94)
(OUT/'reference_inventory.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
