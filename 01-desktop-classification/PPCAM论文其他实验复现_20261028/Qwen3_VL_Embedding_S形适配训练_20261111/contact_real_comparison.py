import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

p=argparse.ArgumentParser();p.add_argument('directory');a=p.parse_args();root=Path(a.directory)
rows=json.loads((root/'predictions.json').read_text(encoding='utf-8'))[:4]
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
canvas=Image.new('RGB',(1200,len(rows)*335),(247,248,250));draw=ImageDraw.Draw(canvas)
keys=['baseline','adapted','paraphrase','arc_query'];titles=['Frozen + S text','Adapted + S text','Adapted + paraphrase','Adapted + arc text']
for row,r in enumerate(rows):
    for col,(key,title) in enumerate(zip(keys,titles)):
        with Image.open(root/r['image_id']/(key+'.jpg')) as im:im=im.resize((290,290))
        x=col*300;y=row*335;canvas.paste(im,(x+5,y+25))
        draw.text((x+6,y+4),title,fill='black',font=font)
        draw.text((x+6,y+315),r['image_id'],fill='black',font=font)
canvas.save(root/'first4_contact.png')
print(root/'first4_contact.png')
