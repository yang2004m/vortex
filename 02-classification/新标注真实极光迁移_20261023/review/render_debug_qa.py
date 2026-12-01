from pathlib import Path
import json,hashlib,datetime,sys
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def main():
 assert read(ROOT/'review/numeric_audit.json')['state']=='local_numeric_audit_pass';chosen=read(ROOT/'review/qa_case_selection.json');assert chosen['created_before_any_new_eval'] and not chosen['selection_uses_model_predictions']
 assert sha(__file__)==read(ROOT/'review/qa_extension_binding.json')['source_sha256']
 scored=read(ROOT/'results/scored_predictions.json')['records'];bykey={(r['split'],r['arm'],r['id']):r for r in scored};allmeta={r['id']:r for s in ['dev','test'] for r in read(ROOT/('data/labels_'+s+'.json'))['records']};out=ROOT/'review/qa';out.mkdir(exist_ok=True)
 fontpath=Path('C:/Windows/Fonts/arial.ttf');big=ImageFont.truetype(str(fontpath),20);small=ImageFont.truetype(str(fontpath),15);tiny=ImageFont.truetype(str(fontpath),12);manifest=[]
 for c in chosen['cases']:
  meta=allmeta[c['id']];assert sha(meta['path'])==meta['sha256'];im=Image.open(meta['path']).convert('RGB');assert im.size==(440,440);canvas=Image.new('RGB',(1760,600),'#f1f1f1');draw=ImageDraw.Draw(canvas);arms=[None,'frozen_source_fold0','legacy_replay','new_label_replay'];names=['Human complete annotation','Unchanged common source','Old data replay +60','New labels replay +60']
  for col,arm in enumerate(arms):
   x=440*col;draw.text((x+10,9),names[col],font=big,fill='black');draw.text((x+10,35),c['filename']+' / '+c['split'],font=small,fill='black');canvas.paste(im,(x,65));d=ImageDraw.Draw(canvas)
   for i,b in enumerate(meta['boxes']):
    bb=[x+b[0],65+b[1],x+b[2],65+b[3]];d.rectangle(bb,outline='#00d5e4',width=3);d.text((bb[0]+1,max(65,bb[1]-15)),'G'+str(i),font=tiny,fill='#00e3f2',stroke_width=1,stroke_fill='black')
   if arm:
    row=bykey[(c['split'],arm,c['id'])]
    for i,b in enumerate(row['strict_prediction']['boxes']):
     bb=[x+b[0],65+b[1],x+b[2],65+b[3]];d.rectangle(bb,outline='#ff9900',width=2);d.text((bb[0]+1,min(490,bb[3]+1)),'P'+str(i),font=tiny,fill='#ffad35',stroke_width=1,stroke_fill='black')
    m=row['primary_match'];d.text((x+9,516),'TP '+str(m['tp'])+' | counted FP '+str(m['fp'])+' | FN '+str(m['fn']),font=small,fill='black');d.text((x+9,540),'Predicted '+str(len(row['strict_prediction']['boxes']))+' | human targets '+str(len(meta['boxes'])),font=small,fill='black')
   else:d.text((x+9,516),'Human targets: '+str(len(meta['boxes'])),font=small,fill='black')
   d.text((x+9,569),'Cyan: human GT   Orange: model  |  IoU > 0.5',font=small,fill='black');d.line((x,0,x,599),fill='#999999',width=1)
  path=out/(c['split']+'_'+c['id']+'.png');assert not path.exists();canvas.save(path);manifest.append({**c,'path':str(path),'sha256':sha(path),'width':1760,'height':600,'panels':4,'same_original_image_scale':True,'scientific_publication_figure':False})
 receipt={'state':'four_debug_QA_PNGs_rendered_actual_visual_review_pending','source_sha256':sha(__file__),'case_selection_sha256':sha(ROOT/'review/qa_case_selection.json'),'scored_input_sha256':sha(ROOT/'results/scored_predictions.json'),'font':str(fontpath),'font_sha256':sha(fontpath),'records':manifest,'time':utc()};(ROOT/'review/qa_render_manifest.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()
