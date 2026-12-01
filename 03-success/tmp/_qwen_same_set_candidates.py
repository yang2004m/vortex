import json, math
from pathlib import Path
from PIL import Image, ImageDraw, ImageOps

root = Path.cwd()
data = next((root/'data').glob('*150*20261111'))
out = root/'qwen_region_descriptions_20261118'
records = json.loads((data/'annotations.json').read_text(encoding='utf-8'))['images']
ids = ['original100_target_T0026','new50_positive_N0042','new50_positive_N0017','original100_target_T0083','new50_positive_N0016','original100_target_T0001','original100_target_T0038','original100_target_T0061','new50_positive_N0026','new50_positive_N0035']
sheet = Image.new('RGB', (960, len(ids)*112), '#222222')
draw = ImageDraw.Draw(sheet)
rows = {}
for i, name in enumerate(ids):
    r = next(r for r in records if r['image_id'] == name)
    im = Image.open(data/r['image']).convert('RGB')
    a,b,c,d = [f(v) for f,v in zip((math.floor,math.floor,math.ceil,math.ceil), r['box_xyxy'])]
    w,h = c-a,d-b
    xmid,ymid = im.width/2,im.height/2
    candidates = []
    for x,y in [(a,b-h-12),(a-w-12,b),(c+12,b),(a,d+12),
                (int(xmid*.55-w/2),int(ymid*.55-h/2)),
                (int(xmid*1.45-w/2),int(ymid*.55-h/2)),
                (int(xmid*.55-w/2),int(ymid*1.45-h/2)),
                (int(xmid*1.45-w/2),int(ymid*1.45-h/2))]:
        box = (x,y,x+w,y+h)
        if not (x+w+8<=a or x>=c+8 or y+h+8<=b or y>=d+8):
            continue
        if max(math.hypot(xx-xmid,yy-ymid) for xx in (x,x+w) for yy in (y,y+h)) > min(xmid,ymid)-10:
            continue
        candidates.append(box)
    boxes = [(a,b,c,d)]+candidates
    rows[str(i+1)] = {'image_id':name,'image':str(data/r['image']),'boxes':boxes}
    y = i*112
    draw.text((5,y+3),f'{i+1}: {name.split("_")[-1]}',fill='white')
    thumb = im.copy()
    ImageDraw.Draw(thumb).rectangle(boxes[0], outline='red', width=4)
    sheet.paste(ImageOps.contain(thumb,(86,86)),(5,y+21))
    for j, box in enumerate(boxes):
        x = 105+j*103
        if x+95>sheet.width:
            break
        draw.text((x,y+3),str(j),fill='white')
        sheet.paste(ImageOps.contain(im.crop(box),(95,88)),(x,y+19))
sheet.save(root/'tmp'/'qwen_same_set_candidates.png')
(root/'tmp'/'qwen_same_set_candidates.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
