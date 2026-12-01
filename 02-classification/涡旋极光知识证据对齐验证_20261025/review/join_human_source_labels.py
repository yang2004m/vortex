from pathlib import Path
import json,hashlib,shutil
R=Path(r'D:\classification\涡旋极光知识证据对齐验证_20261025')
S=Path(r'D:\classification\领域文本辅助定位验证_20261024')
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
h=R/'review/setup_history';h.mkdir(exist_ok=True)
for rel in ['data/annotation_cases.json','review/data_readiness.json','project.json']:
 p=R/rel;shutil.copy2(p,h/(p.name+'.before_dev_label_join'))
a=rd(S/'data/source_annotations.json');by={x['image_id']:x for x in a['images']}
x=rd(R/'data/annotation_cases.json')
for r in x['records']:
 z=by[r['id']];assert z['image_sha256']==r['sha256']
 boxes=[[b[k] for k in ('x1','y1','x2','y2')] for b in z['boxes']]
 if r['split']=='train':assert r['source_boxes']==boxes
 r.update(source_boxes=boxes,source_annotation_revision=z['revision'],source_annotation_origin=z['annotation_origin'],source_status=z['status'])
assert sum(len(r['source_boxes']) for r in x['records'])==338
assert sum(len(r['source_boxes']) for r in x['records'] if r['split']=='development')==48
x['source_annotations_sha256']=sha(S/'data/source_annotations.json');put(R/'data/annotation_cases.json',x)
p=rd(R/'project.json');p['annotation_cases_sha256']=sha(R/'data/annotation_cases.json');put(R/'project.json',p)
f=rd(R/'review/data_readiness.json');f['old_development_regions']=48;f['source_annotations_join_checked']=True;put(R/'review/data_readiness.json',f)
put(R/'review/setup_history/dev_label_join_receipt.json',{'state':'PASS','issue':'eval_inputs deliberately omitted labels; first draft incorrectly counted development regions as zero','correction':'Join signed human source_annotations for all321; train boxes exact unchanged; development48; total338','before_web_launch':True,'training_started':False})
print(json.dumps({'train_regions':290,'development_regions':48,'total_regions':338,'all_original_target_boxes_preserved':True}))