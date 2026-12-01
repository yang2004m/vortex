from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from shared import *

record={'state':'PREPARED_PENDING_GPU_PREFLIGHT','time':utc(),'formal_training_started':False,
    'automatic_correctness_scoring':False,'human_review_pending':True,'data_counts':read(ROOT/'protocol.json')['counts'],
    'latest_user_request':'最后不要算F1了，我自己人工核查，判断的对不对',
    'review_url':'http://127.0.0.1:7961/','annotation_url_separate':'http://127.0.0.1:7959/',
    'CPU_input_examples_verified':1034,'automatic_resume':False,'automatic_extension':False}
dump(ROOT/'review/work_status.json',record,new=True)
dump(ROOT/'review/milestones.json',{'prepared':{'time':utc(),'notified':True},'training_launched':None,
    'all_training_to_evaluation':None,'new_predictions':None,'failure':None,'final_delivery':None},new=True)
files=[]
for name in ['background.py','record_preparation.py','browser_QA.json','source_checks.json']:
    path=ROOT/'review'/name;files.append({'path':'review/'+name,'bytes':path.stat().st_size,'sha256':sha(path)})
dump(ROOT/'review/review_source_binding.json',{'time':utc(),'scope':'Review-only orchestration and QA records','files':files},new=True)
print(json.dumps({'state':record['state'],'review_source_files':len(files)}))
