from pathlib import Path
import os,sys,json,time,hashlib,csv,math,shutil
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent.parent
sys.dont_write_bytecode=True
for key,name in [('HF_HOME','cache/hf'),('TORCH_HOME','cache/torch'),('XDG_CACHE_HOME','cache'),('TEMP','tmp'),('TMP','tmp')]:
 os.environ[key]=str(ROOT/name);(ROOT/name).mkdir(parents=True,exist_ok=True)
os.environ['PYTHONDONTWRITEBYTECODE']='1';os.environ['PYTHONUTF8']='1';os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def utc():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def writable(p):
 p=Path(p).resolve();assert p.is_relative_to(ROOT.resolve()),str(p);p.parent.mkdir(parents=True,exist_ok=True);return p
def replace(tmp,p):
 for i in range(60):
  try:os.replace(tmp,p);return
  except PermissionError:
   if i==59:raise
   time.sleep(.05)
def dump(p,x):
 p=writable(p);tmp=p.with_name(p.name+'.writing.'+str(os.getpid()));tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');replace(tmp,p)
def entry(p):return {'path':str(Path(p).resolve()),'bytes':Path(p).stat().st_size,'sha256':sha(p)}
def verify_entry(e):
 p=Path(e['path']);assert p.is_file() and p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],str(p)
def verify_binding():
 b=read(ROOT/'binding.json')
 for e in b['files']:verify_entry(e)
 return sha(ROOT/'binding.json')
def budget():
 p=read(ROOT/'protocol.json');assert shutil.disk_usage(ROOT).free/2**30>=p['budget']['disk_free_floor_GiB'],'Disk free floor reached'
 total=sum(q.stat().st_size for name in ['renders','predictions','results','logs','web'] for q in (ROOT/name).rglob('*') if q.is_file());assert total/2**30<p['budget']['new_output_budget_GiB'],'Output budget reached';return total
P=read(ROOT/'protocol.json')
def cases():return read(ROOT/'data/cases.json')['records']
def pred_path(model,c):return ROOT/'predictions'/model/(c['id']+'.json')
def status(model,state,**kw):dump(ROOT/'results'/('status_'+model+'.json'),dict(model=model,state=state,time=utc(),pid=os.getpid(),total=P['cases'],optimizer_updates=0,**kw))
def validate_row(row,c,model,binding):
 assert row['id']==c['id'] and row['image_sha256']==c['sha256'] and row['model']==model and row['binding_sha256']==binding
 source=next(s for s in P[model]['source_finals'] if s['fold']==c['source_fold']);expected=source.get('sha256',source.get('file_sha256'))
 assert row['source_fold']==c['source_fold'] and row['checkpoint_sha256']==expected
 for b in row['boxes']:
  assert all(math.isfinite(b[k]) for k in ['x1','y1','x2','y2']) and 0<=b['x1']<b['x2']<=c['width'] and 0<=b['y1']<b['y2']<=c['height']
  assert b.get('score') is None or 0<=b['score']<=1
 return True
def completed(model,c,binding):
 p=pred_path(model,c)
 if not p.exists():return False
 row=read(p);validate_row(row,c,model,binding);verify_entry(row['render']);return True

def render(c,row):
 from PIL import Image,ImageDraw,ImageFont
 assert sha(c['path'])==c['sha256'];im=Image.open(c['path']).convert('RGB');assert list(im.size)==[c['width'],c['height']]
 d=ImageDraw.Draw(im);color=(255,174,54) if row['model']=='qwen' else (0,235,240)
 try:font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
 except OSError:font=ImageFont.load_default()
 for i,b in enumerate(row['boxes'],1):
  d.rectangle([b[k] for k in ['x1','y1','x2','y2']],outline=color,width=2)
  text='P'+str(i)+((' %.3f'%b['score']) if b.get('score') is not None else '')
  x=max(0,min(c['width']-90,b['x1']));y=max(0,b['y1']-17);box=d.textbbox((x,y),text,font=font);d.rectangle(box,fill=(0,0,0));d.text((x,y),text,fill=color,font=font)
 canvas=Image.new('RGB',(im.width,im.height+45),(20,25,35));canvas.paste(im,(0,45));d=ImageDraw.Draw(canvas)
 d.text((7,4),c['filename'],fill='white',font=font);label=('Qwen original SFT' if row['model']=='qwen' else 'Dedicated detector448 seed26')+' | '+str(len(row['boxes']))+' boxes | fold'+str(row['source_fold'])
 d.text((7,24),label,fill=color if row['boxes'] else (255,125,125),font=font)
 p=writable(ROOT/'renders'/row['model']/(c['id']+'.jpg'));tmp=p.with_name(p.name+'.writing.'+str(os.getpid()));canvas.save(tmp,format='JPEG',quality=94,subsampling=0);replace(tmp,p);return entry(p)
def commit(c,model,binding,boxes,source,**extra):
 assert not pred_path(model,c).exists(),'Completed record already exists'
 row=dict(schema=1,id=c['id'],filename=c['filename'],model=model,image_sha256=c['sha256'],image_path=c['path'],width=c['width'],height=c['height'],coordinate_system='original continuous pixel xyxy; origin top-left; no +1 area',source_fold=c['source_fold'],fold_policy=c['fold_policy'],checkpoint_sha256=source.get('sha256',source.get('file_sha256')),binding_sha256=binding,boxes=boxes,created_utc=utc(),optimizer_updates=0,**extra)
 validate_row(row,c,model,binding);row['render']=render(c,row);dump(pred_path(model,c),row);return row

def write_csv(path,fields,rows):
 p=writable(path);tmp=p.with_name(p.name+'.writing.'+str(os.getpid()))
 with tmp.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:r.get(k,'') for k in fields} for r in rows)
 replace(tmp,p)
def refresh(exports=False):
 catalog=[];allrows={m:[] for m in ['qwen','detector']};boxrows=[];imagerows=[]
 for c in cases():
  view={k:c[k] for k in ['id','filename','source_fold','folder_label_conflict','human_review','legacy39_id','fold_policy']}
  for m in allrows:
   p=pred_path(m,c)
   if not p.exists():view[m]=None;continue
   r=read(p);allrows[m].append(r);view[m]=dict(count=len(r['boxes']),result_status=r['result_status'],provenance=r['provenance']);imagerows.append(dict(model=m,id=c['id'],filename=c['filename'],image_sha256=c['sha256'],source_fold=c['source_fold'],image_width=c['width'],image_height=c['height'],box_count=len(r['boxes']),result_status=r['result_status'],checkpoint_sha256=r['checkpoint_sha256'],provenance=r['provenance'],prediction_json=str(p),annotated_image=r['render']['path']))
   for i,b in enumerate(r['boxes'],1):boxrows.append(dict(model=m,id=c['id'],filename=c['filename'],image_sha256=c['sha256'],source_fold=c['source_fold'],image_width=c['width'],image_height=c['height'],prediction_id='P'+str(i),**b,checkpoint_sha256=r['checkpoint_sha256'],provenance=r['provenance']))
  catalog.append(view)
 counts={m:dict(completed=len(rr),with_boxes=sum(bool(r['boxes']) for r in rr),no_boxes=sum(not r['boxes'] for r in rr),boxes=sum(len(r['boxes']) for r in rr),cached=sum(r['provenance']=='verified_previous_inference' for r in rr)) for m,rr in allrows.items()}
 dump(ROOT/'web/catalog.json',dict(total=P['cases'],updated_utc=utc(),counts=counts,records=catalog))
 if exports:
  fields=['model','id','filename','image_sha256','source_fold','image_width','image_height','prediction_id','x1','y1','x2','y2','score','checkpoint_sha256','provenance']
  write_csv(ROOT/'results/box_coordinates.csv',fields,boxrows);write_csv(ROOT/'results/image_results.csv',list(imagerows[0]) if imagerows else ['model','id'],imagerows)
  for m,rr in allrows.items():dump(ROOT/'results'/('predictions_'+m+'.json'),dict(model=m,coordinate_system='original pixel xyxy',total_expected=P['cases'],completed=len(rr),records=rr))
 return counts
