from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,re,collections
R=Path(r'D:\classification\涡旋极光知识证据对齐验证_20261025')
S=Path(r'D:\classification\领域文本辅助定位验证_20261024')
B=Path(r'D:\classification\双模型涡旋全量预测_20261024')
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()
def put(rel,obj):
 p=R/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
assert not (R/'project.json').exists(),'Refuse to reset an existing annotation project'
for d in ['code','data','web','state','logs','review','results','tmp','cache']:(R/d).mkdir(exist_ok=True)
train=rd(S/'data/train.json')['records'];dev=rd(S/'data/eval_inputs.json')['records'];cases=rd(B/'data/cases.json')['records'];oldsplit=rd(S/'data/split.json')
known={r['sha256'] for r in train+dev};dates={d for r in train+dev for d in r['dates']}|set(oldsplit['all_prior48_dates'])
pool=[r for r in cases if r['sha256'] not in known and r['dates'] and not(set(r['dates'])&dates)]
for r in train+dev:assert sha(r['path'])==r['sha256']
records=[]
for split,rs in [('train',train),('development',dev)]:
 for r in rs:
  records.append(dict(id=r['id'],path=r['path'],filename=r['filename'],sha256=r['sha256'],width=r['width'],height=r['height'],dates=r['dates'],group_id=r['group_id'],split=split,source_boxes=r.get('boxes',[]),source_annotation_revision=r.get('annotation_revision'),source_annotation_origin=r.get('annotation_origin'),source_status=r.get('status'),source_labels_are_human_reviewed=True,prospective_test=False))
put('data/annotation_cases.json',{'schema':1,'records':records,'source_train_sha256':sha(S/'data/train.json'),'source_dev_sha256':sha(S/'data/eval_inputs.json')})
put('data/unseen_date_candidate_pool.json',{'role':'metadata-only candidates, no new ground truth, not yet independent test','records':[{'id':r['id'],'path':r['path'],'filename':r['filename'],'sha256':r['sha256'],'width':r['width'],'height':r['height'],'dates':r['dates']} for r in pool]})
attrs=[{'id':'turning_contour','name':'轮廓转向或卷曲','description':'目标中能沿可见轮廓追踪到方向变化、卷曲或折叠。不要求完整S形、闭环或圆形。普通直弧或孤立亮点不能仅凭亮度记为可见。','positive_text':'A visibly turning, curled, or folded auroral contour is present in the region.','negative_text':'No visibly turning, curled, or folded auroral contour can be identified in the region.'},{'id':'arc_connection','name':'与邻近极光弧相连','description':'目标与邻近极光弧之间有可以追踪的连接。不把空间靠近自动当作相连；曝光、遮挡或边界不足时选无法判断。','positive_text':'The regional structure is visibly connected to a neighbouring auroral arc.','negative_text':'A visible connection to a neighbouring auroral arc is absent in the region.'},{'id':'traceable_extent','name':'形态范围可连贯追踪','description':'目标的形态轮廓或连贯延伸范围能够在图中辨认；不等于要求所有像素都亮，也不要求轮廓完整闭合。范围模糊时选无法判断。','positive_text':'The regional morphology has a visibly traceable coherent contour or extent.','negative_text':'A coherent contour or extent cannot be visibly traced for the regional morphology.'}]
put('data/evidence_schema.json',{'schema':'aurora_observable_evidence_v1','status':'operational definitions for human confirmation; not universal physical laws','attributes':attrs,'values':{'present':'可见','absent':'未见','uncertain':'无法判断'},'default':None,'require_explicit_value_for_every_box_attribute':True,'no_physical_rotation_or_vorticity_label':True})
config={'schema':1,'project_id':'aurora-evidence-20261025-v1','name':'涡旋极光形态证据标注','port':7953,'annotation_cases_sha256':sha(R/'data/annotation_cases.json'),'evidence_schema_sha256':sha(R/'data/evidence_schema.json'),'source_1200_root':r'D:\classification\领域文本长程预算对照_20261024','storage':'state','no_source_annotation_writes':True,'new_training_authorized':True,'old4800_remains_cancelled':True}
put('project.json',config)
report={'state':'DATA_READY_FOR_HUMAN_EVIDENCE_NOT_READY_FOR_TRAINING','time_utc':datetime.now(timezone.utc).isoformat(),'old_train_images':len(train),'old_development_images':len(dev),'old_train_regions':sum(len(r.get('boxes',[])) for r in train),'old_development_regions':sum(len(r.get('boxes',[])) for r in dev),'old_train_negatives':sum(not r.get('boxes') for r in train),'source321_image_sha_verified':True,'human_evidence_labels_available':0,'old_known_sha_count':len(known),'old_dates_including_prior48':len(dates),'new_date_candidate_images':len(pool),'new_date_candidate_dates':len({d for r in pool for d in r['dates']}),'candidate_pool_is_not_ground_truth':True,'near_duplicate_screening_pending':True,'prospective_test_not_yet_locked':True,'new_optimizer_updates':0,'new_generations':0,'old_experiments_read_only':True,'gate':'Real evidence-supervised training requires explicit human labels; pending data is never replaced by model guesses.'}
put('review/data_readiness.json',report)
put('review/current_authorization.json',{'date':'2026-10-25','instructions':['按照知识与局部视觉证据对齐方案继续实验','提供标注网页，由用户确认形态标签','目标是学习可迁移知识并用少量人工标签适配，检验判断捷径'],'old4800_restart_authorized':False,'human_evidence_ground_truth_must_not_be_fabricated':True,'new_main_method_not_yet_implemented':True})
print(json.dumps(report,ensure_ascii=True))