"""Discovery only: both configured scholarly engines; preserve provenance/errors."""
from pathlib import Path
import sys,json,datetime,contextlib,io,os
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,'C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/paper_search/scripts')
from hybrid_scholar import HybridScholar

queries=[
    'vision language knowledge conflict grounding',
    'visual reasoning crop tool reinforcement learning',
    'fine grained visual attributes instruction tuning',
    'incomplete annotations object detection vision language'
]
out=ROOT/'literature';out.mkdir(parents=True,exist_ok=True)
records=[]
for n,q in enumerate(queries,1):
    log=io.StringIO()
    try:
        with contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
            result=HybridScholar().search_papers(q,limit=8)
        state='COMPLETED_WITH_ENGINE_STATUS_IN_LOG'
    except Exception as e:
        result={};log.write(type(e).__name__+': '+str(e));state='FAILED'
    diagnostic=log.getvalue()
    secret=os.environ.get('ANYSEARCH_API_KEY','')
    if secret:diagnostic=diagnostic.replace(secret,'<REDACTED>')
    record={'query':q,'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'state':state,'both_engines_requested':True,'result':result,'engine_diagnostics':diagnostic,
        'use':'Discovery metadata, not a verified scientific conclusion'}
    (out/f'query_{n}.json').write_text(json.dumps(record,ensure_ascii=False,indent=2,default=lambda x:x.to_dict()),encoding='utf-8')
    records.append(record)
    print(json.dumps({'query':n,'state':state,'stats':result.get('stats',{}),'diagnostics':diagnostic[:700]},ensure_ascii=True),flush=True)
(out/'all_queries.json').write_text(json.dumps(records,ensure_ascii=False,indent=2,default=lambda x:x.to_dict()),encoding='utf-8')
