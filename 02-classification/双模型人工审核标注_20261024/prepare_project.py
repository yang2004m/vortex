from pathlib import Path
import json,hashlib,uuid
ROOT=Path(__file__).resolve().parent
SOURCE=Path(r'D:\classification\双模型涡旋全量预测_20261024')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
assert not (ROOT/'project.json').exists()
assert read(SOURCE/'results/pipeline_status.json')['state']=='complete_local_audit'
assert sha(SOURCE/'reproduction_manifest.json')=='369a93ec66cf767f40f1d4760b1052b02b39b0f9e09c108b08c73c83b5ceec23'
manifest=read(SOURCE/'reproduction_manifest.json');bound={e['path']:e for e in manifest['output_files']};cc=read(SOURCE/'data/cases.json')['records'];rows=[]
for c in cc:
 models={}
 for m in ['qwen','detector']:
  p=SOURCE/'predictions'/m/(c['id']+'.json');e=bound[str(p)];assert sha(p)==e['sha256'];v=read(p);assert v['image_sha256']==c['sha256'];models[m]=dict(path=str(p),sha256=e['sha256'],boxes=v['boxes'],result_status=v['result_status'],checkpoint_sha256=v['checkpoint_sha256'],source_fold=v['source_fold'])
 rows.append(dict(c,models=models))
dump(ROOT/'data/source_index.json',dict(records=rows,source=str(SOURCE),scope='All3138 directory-labelled real images, exact duplicates merged; previous human reviews remain reference metadata only, not auto-accepted annotations'))
dump(ROOT/'project.json',dict(project_id=str(uuid.uuid4()),name='双模型人工审核与画框',app_version='1.0.0',source_root=str(SOURCE),source_manifest_sha256=sha(SOURCE/'reproduction_manifest.json'),source_index_sha256=sha(ROOT/'data/source_index.json'),total=len(rows),class_name='auroral_vortex',YOLO_class_id=0,COCO_category_id=1,port=7948,python=r'D:\CodexEnvs\classification\python.exe',storage=str(ROOT/'state'),export_policy='Only explicitly accepted positive boxes and explicitly confirmed negative images; skipped/unreviewed excluded; no automatic random train/validation split'))
print(json.dumps({'prepared_images':len(rows),'existing_labels_imported_as_confirmed':0,'training_updates':0},ensure_ascii=True))
