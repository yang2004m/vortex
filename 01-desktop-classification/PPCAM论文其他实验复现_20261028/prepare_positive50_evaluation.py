"""Freeze50 new positives; reuse the verified read-only105-model inference path."""
from pathlib import Path
from datetime import datetime,timezone
import collections,difflib,hashlib,json,re,shutil,tarfile
from PIL import Image
PROJECT=Path(__file__).resolve().parent
SOURCE=PROJECT.parent/'000/11'
OUT=PROJECT/'新正类50图全模型审查_20261106_0936'
PREVIOUS=PROJECT/'负类204图全模型评估_20261106_0836'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,o):Path(p).write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8')
OUT.mkdir(exist_ok=False);(OUT/'images').mkdir()
manifest=read(PROJECT/'B方案_云端完整消融_20261104/aurora_b_cloud/data/manifest.json')
old=read(PROJECT/'Qwen视觉解冻加速_20261105/review/100图冻结解冻对照_20261106_0600/review_data.json')
bysha=collections.defaultdict(list);byid=collections.defaultdict(list)
for r in manifest:
    bysha[r['image_sha256']].append({k:r.get(k) for k in ('id','domain','split','label')})
    if r['domain']=='real':byid[r['id']].append({k:r.get(k) for k in ('id','split','label','image_sha256')})
rows=[]
for i,p in enumerate(sorted(SOURCE.glob('*.jpg')),1):
    with Image.open(p) as im:im.verify()
    with Image.open(p) as im:w,h=im.size
    key=f'positive_N{i:04d}';destination=OUT/'images'/(key+'.jpg');shutil.copyfile(p,destination);digest=sha(p);assert sha(destination)==digest
    match=re.search(r'N\d{8}G\d{6}',p.name);frame=match.group(0) if match else None
    rows.append(dict(key=key,id=f'N{i:04d}',filename=p.name,original_path=str(p),image='images/'+destination.name,
                     image_sha256=digest,width=w,height=h,label=1,ground_truth_box=None,
                     label_provenance='User explicitly identified directory000/11 as new positives; localization is pending human selection',
                     frame_identifier=frame,frame_identifier_matches_existing_real_data=byid.get(frame,[]),
                     exact_sha_matches_existing_data=bysha.get(digest,[]),
                     frame_name_training_overlap=any(x['split'] in ('train','validation') for x in byid.get(frame,[]))))
assert len(rows)==50 and len({r['image_sha256'] for r in rows})==50
assert all((r['width'],r['height'])==(440,440) for r in rows)
save(OUT/'positive_manifest.json',rows)
shutil.copyfile(PREVIOUS/'weight_reference_manifest.json',OUT/'weight_reference_manifest.json')
save(OUT/'model_reference.json',[{k:m[k] for k in ('id','job','seed','title','category','config','classifier_trained')} for m in old['models_data']])
policy=read(PREVIOUS/'frozen_evaluation_policy.json')
policy.update(scope='All105 fixed-final models, all50 user-designated new positives',positive_evaluation='No localization metrics or final boxes before explicit human review',
              localization_match_iou=None,negative_localization_rule=None,new_optimizer_updates=0,
              review='Independent local review store, no automatic candidate acceptance, original100 annotations untouched',
              created_utc=datetime.now(timezone.utc).isoformat())
save(OUT/'frozen_evaluation_policy.json',policy)
original=(PREVIOUS/'negative_infer.py').read_text(encoding='utf-8')
code=original.replace('negative','positive').replace('204','50').replace('21420','5250').replace('2184','644')
code=code.replace("r['label']==0","r['label']==1").replace("label=0,**p","label=1,**p")
code=code.replace('==220','==66')
code=code.replace('positive_false_boxes','predicted_boxes').replace('classification_false_positives','predicted_positive')
# The decoder, precision, batching, weight loader and16-reference parity calculations are unchanged.
assert 'negative' not in code and '204' not in code and '2184' not in code
assert "r['label']==1" in code and 'new_encoder_forwards=644' in code
compile(code,'positive_infer.py','exec');(OUT/'positive_infer.py').write_text(code,encoding='utf-8')
diff=''.join(difflib.unified_diff(original.splitlines(True),code.splitlines(True),fromfile='verified_negative_infer.py',tofile='positive50_infer.py'))
(OUT/'inference_adaptation.diff').write_text(diff,encoding='utf-8')
runner=(PREVIOUS/'run_worker.py').read_text(encoding='utf-8').replace('negative_infer.py','positive_infer.py')
(OUT/'run_worker.py').write_text(runner,encoding='utf-8');compile(runner,'run_worker.py','exec')
receipt=dict(status='PASS',images=50,unique_image_sha=50,image_level_label=1,localization_status='PENDING_HUMAN_REVIEW',
    exact_sha_overlap_with_old_target100=sum(r['image_sha256'] in {x['image_sha256'] for x in old['images']} for r in rows),
    frame_identifier_overlap_by_split={s:sum(any(x['split']==s for x in r['frame_identifier_matches_existing_real_data']) for r in rows) for s in ('train','validation','test_unboxed')},
    manifest_sha256=sha(OUT/'positive_manifest.json'),policy_sha256=sha(OUT/'frozen_evaluation_policy.json'),
    verified_previous_inference_sha256=sha(PREVIOUS/'negative_infer.py'),adapted_code_sha256=sha(OUT/'positive_infer.py'),
    expected_models=105,expected_positive_prediction_rows=5250,expected_head_images=6930,expected_encoder_images=644,
    new_optimizer_updates=0,old_annotation_files_modified=False)
save(OUT/'preparation_receipt.json',receipt)
names=['positive_infer.py','run_worker.py','positive_manifest.json','frozen_evaluation_policy.json','weight_reference_manifest.json','preparation_receipt.json']
files=[OUT/n for n in names]+sorted((OUT/'images').glob('*.jpg'))
with tarfile.open(OUT/'input_bundle.tar.gz','w:gz',compresslevel=1) as t:
    for p in files:t.add(p,arcname=p.relative_to(OUT).as_posix(),recursive=False)
save(OUT/'input_bundle_receipt.json',dict(files=len(files),bytes=(OUT/'input_bundle.tar.gz').stat().st_size,sha256=sha(OUT/'input_bundle.tar.gz')))
print(json.dumps(dict(directory=str(OUT),preparation=receipt,bundle=read(OUT/'input_bundle_receipt.json')),ensure_ascii=False,indent=2))
