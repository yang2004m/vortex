from pathlib import Path
from datetime import datetime,timezone
import sys,json,uuid,copy,zipfile,hashlib
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code'))
from store import Store,Conflict
storage=R/'review'/('backend_fixture_'+uuid.uuid4().hex[:10]);s=Store(storage,test_mode=True);checks=[]
def ok(name,condition):
 assert condition,name;checks.append(name)
def payload(i,revision=0):
 a=s.base(i);return dict(request_id=str(uuid.uuid4()),base_revision=revision,status='confirmed',regions=copy.deepcopy(a['regions']),note='隔离测试记录，非真实人工标注',full_image_reviewed=True,definitions_acknowledged=True,knowledge_preview_sha256=s.config['knowledge_preview_sha256'])
def reject(i,p,typ=ValueError):
 try:s.save(i,p)
 except typ:return True
 return False
single=next(r for r in s.records if r['split']=='train' and len(r['source_boxes'])==1);i=single['id'];p=payload(i)
ok('unmarked_attributes_rejected',reject(i,p))
for r in p['regions']:r['attributes']={a:'uncertain' for a in s.attrs}
a=s.save(i,p);ok('explicit_uncertain_accepted',a['revision']==1 and all(v=='uncertain' for v in a['regions'][0]['attributes'].values()))
ok('qa_not_human_and_not_training_eligible',a['annotation_origin']=='synthetic_qa_fixture' and not a['training_eligible'])
ok('idempotent_retry_same_revision',s.save(i,p)['revision']==1)
q=copy.deepcopy(p);q['note']='different';ok('idempotency_conflict_rejected',reject(i,q,Conflict))
q=copy.deepcopy(p);q['request_id']=str(uuid.uuid4());ok('stale_revision_rejected',reject(i,q,Conflict))
q=payload(i,1)
for r in q['regions']:r['attributes']={a:'present' for a in s.attrs}
q['regions'][0]['box']=[0.25,1.125,10.875,22.5];a=s.save(i,q);ok('continuous_coordinates_not_rounded',a['boxes'][0]==[0.25,1.125,10.875,22.5]);ok('changed_source_boxes_flagged',a['source_target_boxes_changed'])
for label,value in [('boolean_coordinate',True),('nan_coordinate',float('nan')),('infinite_coordinate',float('inf')),('out_of_bounds',-1)]:
 z=copy.deepcopy(q);z['request_id']=str(uuid.uuid4());z['base_revision']=2;z['regions'][0]['box'][0]=value;ok(label+'_rejected',reject(i,z))
z=copy.deepcopy(q);z['request_id']=str(uuid.uuid4());z['base_revision']=2;z['full_image_reviewed']=False;ok('unreviewed_full_image_rejected',reject(i,z))
z=copy.deepcopy(q);z['request_id']=str(uuid.uuid4());z['base_revision']=2;z['regions'][0]['attributes']['invented']='present';ok('invented_attribute_rejected',reject(i,z))
negative=next(r for r in s.records if r['split']=='train' and not r['source_boxes']);n=payload(negative['id']);s.save(negative['id'],n);ok('confirmed_empty_image_kept',s.current(negative['id'])['boxes']==[])
z=payload(negative['id'],1);z['regions']=[{'box':[10.5,12.25,70.75,90.125],'role':'distractor','attributes':{a:'absent' for a in s.attrs}}];na=s.save(negative['id'],z);ok('distractor_not_positive_target',len(na['regions'])==1 and na['boxes']==[])
skip=next(r for r in s.records if len(r['source_boxes'])==1 and r['id']!=i);z=payload(skip['id']);z['status']='skipped';z['full_image_reviewed']=False;s.save(skip['id'],z);ok('skip_never_training_eligible',not s.current(skip['id'])['training_eligible'])
fresh=Store(storage,test_mode=True);ok('durable_reload_preserves_revision',fresh.current(i)['revision']==2)
e=s.export()
with zipfile.ZipFile(e['path']) as archive:
 j=json.loads(archive.read('annotations.json'));ok('export_only_confirmed',j['image_count']==2);ok('export_is_explicitly_qa',j['test_mode']);ok('export_original_image_sha',hashlib.sha256(archive.read('images/'+i+'.jpg')).hexdigest()==single['sha256']);ok('export_csv_contains_distractor',b'distractor' in archive.read('region_attributes.csv'));ok('negative_retained_in_image_csv',negative['id'].encode() in archive.read('image_results.csv'))
ok('priority_batch_train_only',len(s.queue)==34 and all(r['split']=='train' for r in s.queue));ok('priority_24_positive10_negative',sum(bool(r['source_boxes']) for r in s.queue)==24 and sum(not r['source_boxes'] for r in s.queue)==10)
z=copy.deepcopy(q);z['request_id']=str(uuid.uuid4());z['base_revision']=2;z['knowledge_preview_sha256']='stale';ok('stale_knowledge_version_rejected',reject(i,z))
result={'state':'PASS','time':datetime.now(timezone.utc).isoformat(),'checks':checks,'count':len(checks),'storage':str(storage),'all_fixture_annotations_are_synthetic':True,'production_annotations_created':0,'new_training_updates':0};(R/'review/backend_test_receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps({'state':'PASS','checks':len(checks),'production_annotations_created':0}))