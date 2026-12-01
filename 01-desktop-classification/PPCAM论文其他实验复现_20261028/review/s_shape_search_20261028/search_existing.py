import json, sqlite3, hashlib, re
from pathlib import Path
from PIL import Image, ImageDraw

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
DB=Path('D:/classification/双模型人工审核标注_20261024/state/annotations.sqlite3')
def read_db(p, query):
    c=sqlite3.connect(p.as_uri()+'?mode=ro',uri=True)
    c.execute('PRAGMA query_only=ON')
    rows=c.execute(query).fetchall(); c.close(); return rows
rows=[json.loads(x[0]) for x in read_db(DB,'SELECT r.annotation_json FROM revisions r JOIN current c ON r.image_id=c.image_id AND r.revision=c.revision ORDER BY r.image_id')]
pred=json.loads((ROOT/'CAM/results/maps_final/predictions.json').read_text(encoding='utf-8'))
if isinstance(pred,dict):
    print('prediction keys',list(pred)); pred=pred.get('records',pred.get('predictions',[]))
loc={r['image_sha256']:r['source_id'] for r in pred}
single=[]
for r in rows:
    if r['status']=='accepted' and len(r['boxes'])==1:
        r['localization_id']=loc.get(r['image_sha256'])
        single.append(r)
single.sort(key=lambda r:(r['localization_id'] is None, r['filename']))
for i,r in enumerate(single,1): r['screen_id']=f'S{i:03d}'
for start in range(0,len(single),30):
    sheet=Image.new('RGB',(6*224,5*250),'#101010'); d=ImageDraw.Draw(sheet)
    for j,r in enumerate(single[start:start+30]):
        p=Path(r.get('clean_image_path') or DB.parent/'originals'/f"{r['image_id']}.jpg")
        im=Image.open(p).convert('RGB'); im.thumbnail((220,220)); x=(j%6)*224;y=(j//6)*250
        sheet.paste(im,(x,y))
        b=r['boxes'][0]; box=[b[k]*.5 for k in ['x1','y1','x2','y2']]
        d.rectangle([x+box[0],y+box[1],x+box[2],y+box[3]],outline='#ffad35',width=1)
        d.text((x+3,y+221),f"{r['screen_id']} {r.get('localization_id') or ''} {r['annotation_origin'].replace('human_','')}",fill='white')
        d.text((x+3,y+235),r['filename'],fill='white')
    sheet.save(OUT/f'sheet_{start//30+1:02d}.jpg',quality=94)
(OUT/'single_box_inventory.json').write_text(json.dumps(single,ensure_ascii=False,indent=2),encoding='utf-8')
pattern=re.compile(r'(?:[sSＳｓ][型形]|反[Ss]|标准|典型|s.shape)',re.I)
draftdb=Path('D:/classification/框与理由标注_20261026/state/annotations.sqlite3')
drafts=[json.loads(x[0]) for x in read_db(draftdb,'SELECT payload FROM revisions')]
old=json.loads(Path('D:/classification/annotations_all/annotations.json').read_text(encoding='utf-8'))['images']
hits=[]
for source,records in [('draft29',drafts),('manual_originals116',[r for r in old if r.get('manual') and r.get('variant')=='original'])]:
    for r in records:
        s=json.dumps(r,ensure_ascii=False)
        if pattern.search(s): hits.append({'source':source,'record':r})
(OUT/'text_hits.json').write_text(json.dumps(hits,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'accepted':sum(r['status']=='accepted' for r in rows),'single_box':len(single),'single_with_saved_loc_predictions':sum(bool(r.get('localization_id')) for r in single),'text_hits':len(hits),'output':str(OUT)},ensure_ascii=True))
for hit in hits:
    r=hit['record'];print(json.dumps({'source':hit['source'],'id':r.get('image_id',r.get('id')),'filename':r.get('source',r.get('filename')),'reason':r.get('reason'),'verdict':r.get('analysis_verdict'),'regions':r.get('regions')},ensure_ascii=True))
