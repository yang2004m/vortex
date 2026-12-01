"""Meaningful CPU checks for local removal, positive labels and all five source parents."""
from pathlib import Path
from datetime import datetime
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from common import ROOT,read,write
from data import synthesize,PROTOTYPES
def main():
    root=ROOT/'test_artifacts'/datetime.now().strftime('dataset_fixture_%Y%m%d_%H%M%S')
    for s in ['images','masks','geometry']:(root/'dataset'/s).mkdir(parents=True,exist_ok=False)
    refs=read(ROOT/'generator/reference_boxes.json');rows=[]
    for i,p in enumerate(PROTOTYPES):
        ref=next(r for r in refs if r['index']==p['index'] and r['box_index']==0)
        rs,g=synthesize((str(root),'train',i,260000000+i,ref,p))
        assert len(rs)==6 and sum(r['present'] for r in rs)==3
        for d in range(3):
            a=next(r for r in rs if r['difficulty']==d and r['present'])
            b=next(r for r in rs if r['difficulty']==d and not r['present'])
            ap=np.array(Image.open(root/'dataset'/a['image']));bp=np.array(Image.open(root/'dataset'/b['image']))
            assert ap.shape==bp.shape==(440,440) and len(a['boxes'])==1 and b['boxes']==[]
            assert np.abs(ap.astype(float)-bp.astype(float)).sum()>100
            x1,y1,x2,y2=a['boxes'][0];assert 0<=x1<x2<=440 and 0<=y1<y2<=440
        rows.extend(rs)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',14)
    sheet=Image.new('RGB',(1100,2*245),(22,25,31));draw=ImageDraw.Draw(sheet)
    for i in range(5):
        for j,present in enumerate([True,False]):
            r=next(r for r in rows if r['group_id']==f'train_{i:04d}' and r['present']==present and r['difficulty']==1)
            with Image.open(root/'dataset'/r['image']) as im:
                im=im.convert('RGB');di=ImageDraw.Draw(im)
                for box in r['boxes']:di.rectangle(tuple(box),outline='#5effa1',width=2)
                sheet.paste(im.resize((220,220)),(i*220,j*245))
                draw.text((i*220+4,j*245+222),f"原序{r['reference_index']} {'指定折返' if present else '移除折返'}",font=font,fill='white')
    sheet.save(root/'fixture_pairs.png')
    write(root/'receipt.json',{'images':len(rows),'cpu_only':True,'new_forward':0,'new_optimization':0,'status':'PASS'})
    print(str(root),flush=True)
if __name__=='__main__':main()
