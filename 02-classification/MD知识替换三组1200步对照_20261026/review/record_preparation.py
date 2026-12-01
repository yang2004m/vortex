from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'code'))
from shared import *
dump(ROOT/'review/work_status.json',{'state':'PREPARED_PENDING_GPU_PREFLIGHT','time':utc(),'real_updates':0,
    'automatic_F1':False,'human_review':'pending','root':str(ROOT),'review_url':'http://127.0.0.1:7962/',
    'user_scope':'Original A/B/C,1200 each, MD replaces B knowledge, local PC execution',
    'automatic_resume':False,'automatic_extension':False},new=True)
dump(ROOT/'review/human_authorization.json',{'recorded_utc':utc(),
    'request':'能不能把我刚刚上传的md文件当做文本知识，替换之前对比实验的文本知识，进行一次实验',
    'clarification':'旧A/B/C对照，三组各1200步（推荐）','execution_location':'用我本地电脑跑',
    'evaluation':'最后不要算F1了，我自己人工核查，判断的对不对',
    'wall_ceiling_context':'Previously approved24h ceiling retained; new local run only, no older experiment resumed',
    'knowledge_sha256':sha(ROOT/'data/source/knowledge.md')},new=True)
dump(ROOT/'review/milestones.json',{'CPU_ready':{'time':utc(),'notified':True},'training_launched':None,
    'all_training_to_evaluation':None,'new_predictions':None,'failure':None,'final_delivery':None},new=True)
files=[]
for name in ['background.py','record_preparation.py','后续检查说明.md','human_authorization.json','browser_QA.json']:
    path=ROOT/'review'/name;files.append({'path':'review/'+name,'bytes':path.stat().st_size,'sha256':sha(path)})
dump(ROOT/'review/review_source_binding.json',{'time':utc(),'scope':'Review-only orchestration and evidence','files':files},new=True)
print(json.dumps({'state':'PREPARED_PENDING_GPU_PREFLIGHT','review_source_files':len(files)}))
