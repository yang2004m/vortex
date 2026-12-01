from pathlib import Path
import json,hashlib,csv
from datetime import datetime,timezone
R=Path('D:/classification/知识误导定位诊断_20261025')
def read(n):return json.loads((R/n).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for z in iter(lambda:f.read(8*1024*1024),b''):h.update(z)
 return h.hexdigest()
def write(n,d):
 with (R/n).open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def main():
 numeric=read('review/numeric_audit.json');visual=read('review/visual_acceptance.json');assert numeric['state']==visual['state']=='PASS'
 assert visual['actual_images_viewed']==32 and visual['case_count']==4
 assert read('results/supervisor_exit.json')['exit_code']==read('results/audit_exit.json')['exit_code']==0
 p=read('protocol.json');summary=read('results/summary.json');fixture=read('review/baseline_regression.json');assert fixture['state']=='PASS'
 assert summary['new_generations']==323 and summary['cache_reused']==45 and summary['optimizer_updates']==0
 files=[]
 for q in R.rglob('*'):
  if q.is_file() and q.parts[len(R.parts)] in ('results','logs','data','code','web') or q.is_file() and q.name in ('诊断报告.md','实证分析.md','文本条件说明.md','protocol.json','protocol_notes.md'):
   files.append({'path':str(q.relative_to(R)).replace('\\','/'),'bytes':q.stat().st_size,'sha256':sha(q)})
 receipt={'state':'COMPLETE_DIAGNOSTIC_NO_NEW_TRAINING','time':datetime.now(timezone.utc).isoformat(),'url':'http://127.0.0.1:7954/web/index.html','images':46,'conditions':8,'prediction_records':368,'new_generation_starts':323,'new_generations_completed':323,'strict_cache_reuse':45,'optimizer_updates':0,'numeric_audit':'PASS','actual_visual_acceptance':'PASS','actual_images_viewed':32,'role':'previously consumed development diagnostic, not new blind test','old4800_remains_cancelled':True,'automatic_followup_training':False,'same_author_local_audit':True,'independent_reviewer':False,'binding_sha256':sha(R/'binding.json'),'numeric_audit_sha256':sha(R/'review/numeric_audit.json'),'visual_acceptance_sha256':sha(R/'review/visual_acceptance.json'),'checkpoint':p['checkpoint'],'remaining_required_work':[]}
 write('reproduction_manifest.json',{'receipt':receipt,'protocol_sha256':sha(R/'protocol.json'),'files':files,'source_data':'Existing human-selected model-assisted box annotations; 36 single,6 multi,4 negative; 48 boxes; date-excluded from A training but consumed during earlier development','generation':p['generation'],'scoring':p['scoring'],'all_conditions_fixed_before_generation':True,'inference_model_identical_across_conditions':True,'knowledge_sources':read('data/knowledge_sources.json')})
 write('review/completion_receipt.json',receipt)
 (R/'review/work_status.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(receipt,ensure_ascii=True,indent=2))
if __name__=='__main__':main()

