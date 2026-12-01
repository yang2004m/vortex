"""Revisioned local human evidence records. No model guesses and no training hooks."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,math,sqlite3,threading,uuid,csv,io,zipfile
ROOT=Path(__file__).resolve().parents[1]
def utc():return datetime.now(timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def canonical(o):return json.dumps(o,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
class Conflict(Exception):pass
class Store:
 def __init__(self,storage=None,test_mode=False):
  self.test_mode=bool(test_mode)
  self.config=read(ROOT/'project.json');self.schema=read(ROOT/'data/evidence_schema.json')
  assert digest(ROOT/'data/annotation_cases.json')==self.config['annotation_cases_sha256']
  assert digest(ROOT/'data/evidence_schema.json')==self.config['evidence_schema_sha256']
  self.records=read(ROOT/'data/annotation_cases.json')['records'];self.byid={r['id']:r for r in self.records}
  self.knowledge=read(ROOT/'data/knowledge_preview.json')
  assert digest(ROOT/'data/knowledge_preview.json')==self.config['knowledge_preview_sha256']
  self.attrs=[a['id'] for a in self.schema['attributes']]
  self.storage=Path(storage or ROOT/'state').resolve()
  if not self.storage.is_relative_to(ROOT):raise ValueError('Storage outside project')
  self.storage.mkdir(parents=True,exist_ok=True);(self.storage/'exports').mkdir(exist_ok=True)
  self.db=self.storage/'evidence.sqlite3';self.lock=threading.RLock();self.verified=set()
  self.queue=self.make_queue();self.queue_ids={r['id'] for r in self.queue}
  with self.connect() as c:
   c.executescript('''PRAGMA journal_mode=WAL;CREATE TABLE IF NOT EXISTS revisions(image_id TEXT NOT NULL,revision INTEGER NOT NULL,request_id TEXT UNIQUE NOT NULL,payload_sha256 TEXT NOT NULL,annotation TEXT NOT NULL,PRIMARY KEY(image_id,revision));CREATE TABLE IF NOT EXISTS current(image_id TEXT PRIMARY KEY,revision INTEGER NOT NULL);CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);''')
   old=c.execute("SELECT value FROM meta WHERE key='project_id'").fetchone()
   if old and old[0]!=self.config['project_id']:raise ValueError('Project identity mismatch')
   c.execute("INSERT OR IGNORE INTO meta VALUES('project_id',?)",(self.config['project_id'],))
 def connect(self):
  c=sqlite3.connect(self.db,timeout=30);c.row_factory=sqlite3.Row;c.execute('PRAGMA synchronous=FULL');return c
 def make_queue(self):
  train=[r for r in self.records if r['split']=='train'];key=lambda r:hashlib.sha256(('evidence-pilot-v1:'+r['id']).encode()).hexdigest()
  chosen=[];used_dates=set()
  for pred,n in [(lambda r:len(r['source_boxes'])==1,18),(lambda r:len(r['source_boxes'])>=2,6),(lambda r:len(r['source_boxes'])==0,10)]:
   candidates=sorted([r for r in train if pred(r)],key=key)
   for _ in range(min(n,len(candidates))):
    r=next((x for x in candidates if not(set(x['dates'])&used_dates)),candidates[0]);candidates.remove(r);chosen.append(r);used_dates.update(r['dates'])
  return chosen
 def base(self,i):
  if i not in self.byid:raise KeyError('图片不存在')
  r=self.byid[i];return {'image_id':i,'revision':0,'status':'pending','regions':[{'box':b,'role':'target','attributes':{a:None for a in self.attrs}} for b in r['source_boxes']],'note':'','full_image_reviewed':False,'definitions_acknowledged':False}
 def current(self,i,c=None):
  if c is None:
   with self.connect() as c:return self.current(i,c)
  row=c.execute('SELECT r.annotation FROM revisions r JOIN current c ON r.image_id=c.image_id AND r.revision=c.revision WHERE r.image_id=?',(i,)).fetchone()
  return json.loads(row[0]) if row else self.base(i)
 def original(self,i):
  r=self.byid[i];p=Path(r['path'])
  if i not in self.verified:
   if digest(p)!=r['sha256']:raise ValueError('原图SHA校验失败，未使用该图')
   self.verified.add(i)
  return p
 def counts(self):
  with self.connect() as c:annotations=[json.loads(r[0]) for r in c.execute('SELECT r.annotation FROM revisions r JOIN current c ON r.image_id=c.image_id AND r.revision=c.revision')]
  confirmed=[a for a in annotations if a['status']=='confirmed'];t=[a for a in confirmed if self.byid[a['image_id']]['split']=='train']
  return {'total':len(self.records),'saved_images':len(confirmed),'priority_total':len(self.queue),'priority_saved':sum(a['image_id'] in self.queue_ids for a in confirmed),'train_saved':len(t),'development_saved':len(confirmed)-len(t),'target_regions':sum(r['role']=='target' for a in confirmed for r in a['regions']),'distractor_regions':sum(r['role']=='distractor' for a in confirmed for r in a['regions']),'train_dates':len({d for a in t for d in self.byid[a['image_id']]['dates']}),'no_training_running':True,'next_action':'等待用户完成标注后再安排实验'}
 def listing(self,scope='priority',search='',only_pending=False):
  rs=self.queue if scope=='priority' else [r for r in self.records if scope=='all' or r['split']==scope]
  out=[]
  with self.connect() as c:
   for r in rs:
    a=self.current(r['id'],c)
    if only_pending and a['status']=='confirmed':continue
    if search and search.lower() not in (r['filename']+' '+r['id']).lower():continue
    out.append({'id':r['id'],'filename':r['filename'],'split':r['split'],'source_target_count':len(r['source_boxes']),'status':a['status'],'revision':a['revision']})
  return {'records':out,'counts':self.counts()}
 def case(self,i):
  r=self.byid[i];return {'record':{k:v for k,v in r.items() if k!='path'},'annotation':self.current(i)}
 def validate(self,i,p):
  r=self.byid[i]
  if p.get('status') not in ('confirmed','skipped'):raise ValueError('审核状态无效')
  if not isinstance(p.get('base_revision'),int) or isinstance(p['base_revision'],bool):raise ValueError('版本号无效')
  try:uuid.UUID(p.get('request_id',''))
  except Exception:raise ValueError('保存请求编号无效')
  regions=p.get('regions')
  if not isinstance(regions,list) or len(regions)>100:raise ValueError('区域列表无效')
  normalized=[]
  for item in regions:
   if not isinstance(item,dict) or item.get('role') not in ('target','distractor'):raise ValueError('区域类型无效')
   b=item.get('box')
   if not isinstance(b,list) or len(b)!=4 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in b):raise ValueError('坐标必须是四个有限数值')
   x1,y1,x2,y2=b
   if not(0<=x1<x2<=r['width'] and 0<=y1<y2<=r['height']):raise ValueError('框必须在原图范围内，宽高大于0')
   attrs=item.get('attributes')
   if not isinstance(attrs,dict) or set(attrs)!=set(self.attrs):raise ValueError('证据字段不完整')
   allowed=('present','absent','uncertain') if p['status']=='confirmed' else ('present','absent','uncertain',None)
   if any(v not in allowed for v in attrs.values()):raise ValueError('请为每个区域的三项证据明确选择；看不清可选无法判断')
   normalized.append({'box':[float(v) for v in b],'role':item['role'],'attributes':attrs})
  if p['status']=='confirmed' and p.get('knowledge_preview_sha256')!=self.config['knowledge_preview_sha256']:raise ValueError('知识说明版本不一致，请刷新页面后重新确认')
  if p['status']=='confirmed' and (p.get('full_image_reviewed') is not True or p.get('definitions_acknowledged') is not True):raise ValueError('请勾选已检查全图并按当前标注规则确认')
  note=p.get('note','')
  if not isinstance(note,str) or len(note)>2000:raise ValueError('备注最多2000字')
  return normalized
 def save(self,i,p):
  if i not in self.byid:raise KeyError('图片不存在')
  regions=self.validate(i,p);bodysha=hashlib.sha256(canonical({'image_id':i,'payload':p}).encode()).hexdigest();self.original(i)
  with self.lock,self.connect() as c:
   c.execute('BEGIN IMMEDIATE')
   prev=c.execute('SELECT payload_sha256,annotation FROM revisions WHERE request_id=?',(p['request_id'],)).fetchone()
   if prev:
    if prev[0]!=bodysha:raise Conflict('相同保存编号的内容不同，请刷新后重试')
    return json.loads(prev[1])
   current=self.current(i,c)
   if current['revision']!=p['base_revision']:raise Conflict('另一页面已更新此图，请刷新后继续，未覆盖其标注')
   r=self.byid[i];targets=[x['box'] for x in regions if x['role']=='target']
   a={'schema':'aurora_human_evidence_v1','project_id':self.config['project_id'],'image_id':i,'revision':current['revision']+1,'status':p['status'],'created_utc':utc(),'image_sha256':r['sha256'],'filename':r['filename'],'width':r['width'],'height':r['height'],'dates':r['dates'],'group_id':r['group_id'],'split':r['split'],'regions':regions,'boxes':targets,'source_boxes':r['source_boxes'],'source_target_boxes_changed':sorted(targets)!=sorted(r['source_boxes']),'source_annotation_origin':r['source_annotation_origin'],'source_annotation_revision':r['source_annotation_revision'],'full_image_reviewed':p.get('full_image_reviewed') is True,'definitions_acknowledged':p.get('definitions_acknowledged') is True,'note':p.get('note',''),'annotation_origin':'synthetic_qa_fixture' if self.test_mode else 'human_browser_confirmation','coordinate_system':'original continuous pixel xyxy; origin top-left; no +1 area','evidence_schema_sha256':self.config['evidence_schema_sha256'],'knowledge_preview_sha256':self.config['knowledge_preview_sha256'],'knowledge_version':self.knowledge['version'],'training_eligible':not self.test_mode and r['split']=='train' and p['status']=='confirmed','model_attribute_guesses_used':False}
   c.execute('INSERT INTO revisions VALUES(?,?,?,?,?)',(i,a['revision'],p['request_id'],bodysha,canonical(a)));c.execute('INSERT OR REPLACE INTO current VALUES(?,?)',(i,a['revision']));return a
 def export(self):
  with self.lock,self.connect() as c:
   annotations=[json.loads(r[0]) for r in c.execute('SELECT r.annotation FROM revisions r JOIN current c ON r.image_id=c.image_id AND r.revision=c.revision ORDER BY r.image_id')]
  annotations=[a for a in annotations if a['status']=='confirmed']
  if not annotations:raise ValueError('尚无已确认标注，请先保存至少一张')
  export_id=datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8];dest=self.storage/'exports'/export_id;dest.mkdir()
  manifest={'schema':'aurora_human_evidence_export_v1','test_mode':self.test_mode,'export_id':export_id,'created_utc':utc(),'images':annotations,'image_count':len(annotations),'target_box_count':sum(len(a['boxes']) for a in annotations),'region_count':sum(len(a['regions']) for a in annotations),'split_preserved':True,'development_not_training_eligible':True,'old_source_annotations_modified':False,'optimizer_updates':0}
  (dest/'annotations.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
  cols=['image_id','filename','image_sha256','split','revision','region_index','role','x1','y1','x2','y2']+self.attrs+['source_target_boxes_changed']
  with (dest/'region_attributes.csv').open('w',encoding='utf-8-sig',newline='') as f:
   w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
   for a in annotations:
    for j,r in enumerate(a['regions']):w.writerow(dict(image_id=a['image_id'],filename=a['filename'],image_sha256=a['image_sha256'],split=a['split'],revision=a['revision'],region_index=j,role=r['role'],**dict(zip(['x1','y1','x2','y2'],r['box'])),**r['attributes'],source_target_boxes_changed=a['source_target_boxes_changed']))
  with (dest/'image_results.csv').open('w',encoding='utf-8-sig',newline='') as f:
   cols2=['image_id','filename','split','target_boxes','distractor_regions','no_target_confirmed','source_target_boxes_changed'];w=csv.DictWriter(f,fieldnames=cols2);w.writeheader()
   for a in annotations:w.writerow(dict(image_id=a['image_id'],filename=a['filename'],split=a['split'],target_boxes=len(a['boxes']),distractor_regions=sum(r['role']=='distractor' for r in a['regions']),no_target_confirmed=not a['boxes'],source_target_boxes_changed=a['source_target_boxes_changed']))
  source={'project_id':self.config['project_id'],'evidence_schema':self.schema,'knowledge_preview':self.knowledge,'knowledge_preview_sha256':self.config['knowledge_preview_sha256'],'annotation_cases_sha256':self.config['annotation_cases_sha256'],'images':[{'id':a['image_id'],'path':self.byid[a['image_id']]['path'],'sha256':a['image_sha256']} for a in annotations]}
  (dest/'source_manifest.json').write_text(json.dumps(source,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
  zip_path=dest.with_suffix('.zip')
  with zipfile.ZipFile(zip_path,'x',zipfile.ZIP_DEFLATED) as z:
   for p in sorted(dest.iterdir()):z.write(p,p.name)
   for a in annotations:z.write(self.original(a['image_id']),'images/'+a['image_id']+'.jpg')
  receipt={k:manifest[k] for k in ['export_id','image_count','target_box_count','region_count']};receipt.update(path=str(zip_path),sha256=digest(zip_path),download='/api/export/'+export_id+'/download')
  (dest/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');return receipt