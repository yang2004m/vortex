import sys, json, subprocess, concurrent.futures
from pathlib import Path
qs=['auroral fold all sky segmentation','auroral vortex all sky aurora morphology','mechanisms object localization vision language models','activation patching causal tracing vision language model','visual grounding compositional image text retrieval hard negatives','late interaction multimodal retrieval region grounding','counterfactual visual grounding segmentation hallucination','visual information flow vision language models']
script=next((Path.home()/'.codex/skills/math-modeling').rglob('hybrid_scholar.py'))
def work(q):
 p=subprocess.run([sys.executable,str(script),'--query',q,'--limit','14','--json'],capture_output=True,encoding='utf-8',errors='replace',timeout=130)
 return dict(query=q,stdout=p.stdout,stderr=p.stderr[-1800:],exit=p.returncode)
with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
 rows=list(pool.map(work,qs))
Path('tmp/aurora_nov18_dual.json').write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
for r in rows: print(r['query'],r['stdout'][:90],r['stderr'][:160])
