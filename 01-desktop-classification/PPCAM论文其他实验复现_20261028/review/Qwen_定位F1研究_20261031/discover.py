"""Read-only project evidence inventory and public-paper discovery; no model use."""
import csv,hashlib,json,sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
OUT=Path(__file__).resolve().parent;WS=OUT.parents[2]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
if sys.argv[1]=='search':
 sys.path.insert(0,'C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/paper_search/scripts')
 from hybrid_scholar import HybridScholar
 queries=['Qwen3-VL visual grounding','visual grounding small objects detection multimodal','generalized referring expression comprehension zero multiple targets','reinforcement learning visual grounding bounding boxes']
 folder=OUT/'literature';folder.mkdir(exist_ok=True)
 def query(i,q):
  try:r=HybridScholar().search_papers(q,limit=8)
  except Exception as e:r={'query':q,'error':repr(e)}
  write(folder/f'hybrid_query_{i}.json',r);return {'query':q,'keys':list(r),'output':str(folder/f'hybrid_query_{i}.json')}
 with ThreadPoolExecutor(max_workers=4) as pool:
  futures=[pool.submit(query,i,q) for i,q in enumerate(queries,1)]
  for future in as_completed(futures):print(json.dumps(future.result(),ensure_ascii=True),flush=True)
else:
 roots=[Path('D:/classification')/n for n in ['大模型少样本定位后训练_20261023','大模型多目标均衡后训练_20261023','新标注真实极光迁移_20261023','领域文本长程预算对照_20261024','领域文本三组4800步对照_20261025','领域文本三组2400步对照_20261025','知识选择性利用可行性实验_20261025','1200步候选框局部复核对照_20261026','知识流程分层监督对照_20261026','MD知识单组B1200步实验_20261026']]
 roots+=[WS/'qwen_bridge_controls_20261026']
 inventory=[]
 for root in roots:
  item={'root':str(root),'protocol':None,'summary_files':[],'review_status_files':[]}
  p=root/'protocol.json'
  if p.exists():
   v=read(p);item['protocol']={'path':str(p),'sha256':sha(p),'data':v}
  for folder,label in [(root/'results','summary_files'),(root/'review','review_status_files')]:
   if folder.exists():
    for p in folder.glob('*.json'):
     if p.stat().st_size<700000 and any(k in p.name.lower() for k in ['summary','status','exit','completion','pause','integrity','receipt','preparation']):
      try:item[label].append({'path':str(p),'sha256':sha(p),'data':read(p)})
      except Exception as e:item[label].append({'path':str(p),'error':repr(e)})
  inventory.append(item)
 write(OUT/'local_inventory.json',inventory)
 compact=[]
 for item in inventory:
  p=item['protocol']['data'] if item['protocol'] else {}
  compact.append({'root':item['root'],'model':p.get('model_id',p.get('model')),'training':p.get('training'),'counts':p.get('counts'),'statuses':[{ 'file':Path(x['path']).name,'data':x.get('data')} for x in item['review_status_files'] if 'status' in Path(x['path']).name or 'completion' in Path(x['path']).name],'summaries':[{ 'file':Path(x['path']).name,'data':x.get('data')} for x in item['summary_files']]})
 write(OUT/'local_compact.json',compact)
 print(json.dumps([{'root':x['root'],'model':x['model'],'summary_count':len(x['summaries']),'status_count':len(x['statuses'])} for x in compact],ensure_ascii=True))
