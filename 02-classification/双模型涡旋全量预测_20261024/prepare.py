from pathlib import Path
import os,json,hashlib,re,collections,csv,sys,datetime
from PIL import Image
ROOT=Path(__file__).resolve().parent;SOURCE=Path(r'C:\Users\DeepLearningGroup\Desktop\classification\classification');DATA=SOURCE/'data';BASE=ROOT.parent
for d in ['code','data','review','results','logs','tmp','cache','web','renders/qwen','renders/detector','predictions/qwen','predictions/detector']: (ROOT/d).mkdir(parents=True,exist_ok=True)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(name,v):(ROOT/name).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
legacy=read(BASE/'大模型少样本定位后训练_20261023/data/legacy39.json')['records'];legacy_by_sha={r['sha256']:r for r in legacy};datefold={r['date']:r['fold'] for r in legacy};assert len(datefold)==28
UI=BASE/'多目标完整输出对照_20261023/review/human_annotation_workspace';ann=read(UI/'data/annotations.json');cand=read(UI/'data/candidates.json');ann_id={a['id']:a for a in ann['records']};human={c['sha256']:{'status':ann_id[c['id']]['status'],'gt_count':len(ann_id[c['id']]['boxes']),'id':c['id'],'full_image_review':ann_id[c['id']].get('full_image_review',False),'human_confirmation':ann_id[c['id']].get('human_confirmation',False)} for c in cand['records']};grouped={};folder_counts=collections.Counter();bad=[]
for dp,dirs,files in os.walk(DATA,followlinks=False):
 rel=Path(dp).relative_to(DATA)
 if rel.parts and rel.parts[0]=='cat_dog':dirs[:]=[];continue
 for name in files:
  p=Path(dp)/name
  if p.suffix.lower() not in {'.jpg','.jpeg','.png','.bmp','.tif','.tiff','.webp'}:continue
  parts=p.relative_to(DATA).parts;folder_label=None
  if len(parts)>=4 and parts[0] in {'Aurora','Aurora-tscam','Aurora-tscam调整后','Aurora-Vortex-Classification-Dataset'} and parts[1] in {'train','val'} and parts[2] in {'0','1'}:folder_label=int(parts[2])
  digest=sha(p);row={'path':str(p),'relative_path':str(p.relative_to(DATA)),'folder_label':folder_label,'bytes':p.stat().st_size};grouped.setdefault(digest,[]).append(row);folder_counts['/'.join(parts[:-1])]+=1
cases=[];unlabelled=[];dim_counts=collections.Counter();conflicts=0
for digest,aliases in grouped.items():
 labels={a['folder_label'] for a in aliases if a['folder_label'] is not None};h=human.get(digest);human_positive=bool(h and h['status']=='complete' and h['gt_count']>0 and h['full_image_review'] and h['human_confirmation']);eligible=1 in labels or digest in legacy_by_sha or human_positive
 if not eligible:
  if not labels:unlabelled.append({'sha256':digest,'aliases':aliases})
  continue
 def priority(a):
  s=a['relative_path'];return (0 if 'Aurora-tscam调整后' in s and a['folder_label']==1 else 1 if a['folder_label']==1 else 2 if 'loc_test' in s else 3,s)
 aliases=sorted(aliases,key=priority);p=Path(aliases[0]['path'])
 try:
  with Image.open(p) as im:w,hh=im.size;im.verify()
 except Exception as e:bad.append({'sha256':digest,'path':str(p),'error':repr(e)});continue
 assert w>0 and hh>0
 dates=set()
 for a in aliases:
  m=re.search(r'N(\d{8})G',Path(a['path']).name)
  if m:dates.add(m.group(1))
 folds={datefold[d] for d in dates if d in datefold};fold=next(iter(folds)) if len(folds)==1 else 0;policy='prior_heldout_date_fold' if len(folds)==1 else 'fixed_fold0_nonOOF';conflict=labels=={0,1};conflicts+=conflict;dim_counts[f'{w}x{hh}']+=1
 cases.append({'id':'I'+digest[:20],'sha256':digest,'path':str(p),'filename':p.name,'width':w,'height':hh,'dates':sorted(dates),'source_fold':fold,'fold_policy':policy,'fold_date_ambiguity':len(folds)>1,'folder_labels_seen':sorted(labels),'folder_label_conflict':conflict,'human_review':h,'legacy39_id':legacy_by_sha.get(digest,{}).get('id'),'eligibility':{'directory_class1':1 in labels,'legacy_provided_positive':digest in legacy_by_sha,'completed_human_positive':human_positive},'aliases':aliases})
cases.sort(key=lambda r:(0 if r['legacy39_id'] else 1,r['source_fold'],r['filename'],r['sha256']));assert len({r['id'] for r in cases})==len(cases);assert not bad
qfinal=read(BASE/'大模型少样本定位后训练_20261023/results/finals.lock.json')['finals'];detroot=SOURCE/'高分辨率真实定位对照_20261019';dlock=read(detroot/'results/all_finals_lock.json')['payload']['finals'];dfinal=[r for r in dlock if r['seed']==26];assert len(dfinal)==3
native=read(detroot/'results/oof_records.json')['records'];reg=[r for r in native if r['seed']==26 and r['arm']=='geometry_replay448'];assert len(reg)==39
p={'date':'2026-10-24','task':'user-authorized all directory-labelled vortex real-image dual-model prediction gallery','authorization':'用户明确选择：全部已标为涡旋的真实图片（推荐）。本次是新的全量预测任务，取代此前停止旧4380图库的范围限制；不恢复旧图库进程。','data_root':str(DATA),'output_root':str(ROOT),'deduplicate':'exact file SHA256 only; all source aliases retained; no re-encoding/near-duplicate guessing','scope':'directory class1 union across four aurora datasets, plus existing provided/human-confirmed positive frames; cat/dog and images with no positive evidence excluded','cases':len(cases),'qwen':{'reference_root':str(BASE/'Qwen单目标复核_20261024'),'runtime_python':str(BASE/'教师接口试测_20261023/.venv/Scripts/python.exe'),'model_id':'Qwen/Qwen3-VL-4B-Instruct','revision':'ebb281ec70b05090aa6165b016eac8ec08e71b17','model_path':str(BASE/'教师接口试测_20261023/assets/qwen3_vl_4b'),'source_finals':qfinal,'generation':{'max_new_tokens':160,'do_sample':False,'num_beams':1,'max_seconds':90},'prompt':read(BASE/'Qwen单目标复核_20261024/protocol.json')['prompt'],'all_valid_raw_boxes_retained':True,'no_forced_box_on_empty':True},'detector':{'name':'geometry_replay448 seed26 dedicated DINOv2 detector','historical_OOF_F1':32/43,'source_root':str(detroot),'runtime_python':r'D:\CodexEnvs\classification\python.exe','source_finals':dfinal,'input_size':448,'score_threshold':.3,'nms_iou':.3,'topk':10,'peak_kernel':5,'full_model_strict_load':True},'weight_assignment':'same prior held-out date fold for both models if known legacy date, otherwise fixed fold0; never select by appearance or scores; no ensemble','training_updates':0,'spatial_GT_creation':False,'classification_label_is_not_spatial_GT':True,'budget':{'qwen_main_images':len(cases),'detector_main_images':len(cases),'extra_uncommitted_retry_limit':20,'whole_job_wall_hours':12,'disk_free_floor_GiB':20,'new_output_budget_GiB':8},'notes':['74.42% refers to pooled old39 OOF benchmark, not a measured F1 for this unlabeled batch or a single universal checkpoint.','Known folder-label conflicts and existing human-negative/uncertain reviews are flagged, not silently corrected.','Old caches only reused when image SHA, exact assigned checkpoint SHA, preprocessing and generation/decode recipe all match.','Predictions are for inspection, not human annotations or training labels.','Source images stay read-only; no original data/train-val split changes.']}
dump('protocol.json',p);dump('data/cases.json',{'records':cases});dump('data/detector_regression39.json',{'records':reg});dump('data/legacy39.json',{'records':legacy});dump('data/human_annotation_snapshot.json',ann);dump('data/unlabelled_excluded.json',{'records':unlabelled});summary={'source_real_image_files':sum(len(a) for a in grouped.values()),'distinct_real_file_SHA':len(grouped),'eligible_unique_images':len(cases),'eligible_source_aliases':sum(len(r['aliases']) for r in cases),'dimensions':dict(dim_counts),'class0_class1_conflicts':conflicts,'known_human_negatives_still_in_class1_scope':sum(bool(r['human_review'] and r['human_review']['status']=='complete' and r['human_review']['gt_count']==0) for r in cases),'known_uncertain':sum(bool(r['human_review'] and r['human_review']['status']=='uncertain') for r in cases),'legacy39_covered':sum(bool(r['legacy39_id']) for r in cases),'unlabelled_without_positive_evidence':len(unlabelled),'unreadable_images':bad,'folder_counts':dict(folder_counts),'scope_confirmation':'全部已标为涡旋的真实图片（推荐）','created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};dump('review/inventory.json',summary)
with (ROOT/'data/source_aliases.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['id','sha256','canonical_path','alias_path','folder_label','label_conflict','source_fold','fold_policy']);w.writeheader()
 for r in cases:
  for a in r['aliases']:w.writerow({'id':r['id'],'sha256':r['sha256'],'canonical_path':r['path'],'alias_path':a['path'],'folder_label':a['folder_label'],'label_conflict':r['folder_label_conflict'],'source_fold':r['source_fold'],'fold_policy':r['fold_policy']})
print(json.dumps({k:v for k,v in summary.items() if k!='folder_counts'},ensure_ascii=False))
