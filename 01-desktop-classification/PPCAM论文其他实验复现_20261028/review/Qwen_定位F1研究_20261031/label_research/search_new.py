import sys,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
O=Path(__file__).resolve().parent;sys.stdout.reconfigure(encoding='utf-8')
sys.path.insert(0,'C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/paper_search/scripts')
from hybrid_scholar import HybridScholar
queries=['auroral spiral morphology vortex structure','curvature centerline annotation topology segmentation','bounding box label spatial uncertainty','object detection positive unlabeled annotations']
def go(i,q):
 try:r=HybridScholar().search_papers(q,limit=6)
 except Exception as e:r={'query':q,'error':repr(e)}
 (O/f'hybrid_{i}.json').write_text(json.dumps(r,ensure_ascii=False,indent=2,default=lambda x:x.to_dict()),encoding='utf-8')
 return {'query':q,'stats':r.get('stats'),'error':r.get('error')}
with ThreadPoolExecutor(max_workers=4) as pool:
 for f in as_completed([pool.submit(go,i,q) for i,q in enumerate(queries,1)]):print(json.dumps(f.result(),ensure_ascii=False),flush=True)
