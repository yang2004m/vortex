import json,sys
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8');out=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text(encoding='utf-8-sig'))
for p in (out/'literature').glob('hybrid*.json'):
 r=read(p);print(p.name,json.dumps({'stats':r.get('stats'),'error':r.get('error'),'cross':len(r.get('cross_validated',[])),'openalex':len(r.get('openalex_only',[])),'anysearch':len(r.get('anysearch_only',[]))},ensure_ascii=False))
for r in read(out/'local_inventory.json'):
 print('\nROOT',r['root'])
 for x in r['review_status_files']+r['summary_files']:
  v=x.get('data',{});name=Path(x['path']).name
  if name in ['summary.json','completion_receipt.json','work_status.json']:
   print(name, json.dumps({k:v[k] for k in ['state','status','formal_training_started','optimizer_updates_completed','new_optimizer_updates','automatic_resume','formal_comparison_complete','actual_real_generations_completed','data_counts','counts','metrics','aggregate','results'] if k in v},ensure_ascii=False)[:3000], 'KEYS',list(v)[:15])
