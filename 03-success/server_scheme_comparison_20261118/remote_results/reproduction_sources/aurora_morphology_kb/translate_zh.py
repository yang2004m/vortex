import csv,json,time,re,concurrent.futures,requests,zipfile
from pathlib import Path
R=Path(__file__).parent; O=R/'中文参考版';O.mkdir(exist_ok=True)
C=O/'translation_cache.json'
cache=json.loads(C.read_text(encoding='utf-8')) if C.exists() else {}
files=['aurora_literature.csv','selected_literature.csv','aurora_morphology_knowledge.csv','aurora_embedding_texts.csv','dataset_A_minimal.csv','dataset_B_literature_grounded.csv','dataset_C_full.csv','dataset_verified_only.csv','aurora_temporal_knowledge.csv','aurora_physical_knowledge.csv','literature_screening_audit.csv','near_duplicate_review.csv']
fields={'title','abstract','journal','observation_type','morphology_keywords','original_evidence','source_section','observable_features','temporal_features','physical_interpretations','description','feature_tags','verification_status','evidence_type','confidence','class_label','morphology_type','screening','decision'}
fixed={'Vortex':'涡旋','Non-Vortex':'非涡旋','ambiguous':'歧义／待定','high':'高','moderate':'中','context':'背景线索','boundary':'边界形态','unknown':'未知','Abstract':'摘要','Introduction':'引言','Abstract (metadata record)':'摘要（元数据记录）','abstract_excerpt':'摘要原文节选','publisher_full_text_excerpt':'出版社全文原文节选','abstract_context_excerpt':'摘要背景线索节选','unverified':'未核验','crossref_record_retrieved':'已取得Crossref注册元数据','crossref_openalex_title_matched':'Crossref与OpenAlex题名匹配','candidate_only':'仅为候选文献','selected_for_content_screening':'已进入内容初筛','review_shared_geometry_not_automatic_deletion':'复核共有几何特征，不自动删除','ASI explicitly mentioned':'明确提及全天空成像观测','optical imaging mentioned; ASI unconfirmed':'提及光学成像，但未确认使用全天空成像仪','Context-only evidence; no fine geometric claim or binary label extracted from this short excerpt.':'仅提供背景证据线索；未从这段简短节选中提取精细几何结论或二分类标签。'}
cache.update(fixed);tables={};alltexts=set()
for name in files:
 rows=list(csv.DictReader((R/name).open(encoding='utf-8')));tables[name]=rows
 for row in rows:
  for k,v in row.items():
   if k in fields and v and v not in cache:alltexts.add(v)
# A repeated q parameter returns one translation per input; each batch is length-checked.
batches=[];batch=[];size=0
for t in sorted(alltexts):
 n=len(t.encode('utf-8'))*3
 if batch and (size+n>10500 or len(batch)>=15):batches.append(batch);batch=[];size=0
 batch.append(t);size+=n
if batch:batches.append(batch)
def translate(batch):
 params=[('client','dict-chrome-ex'),('sl','en'),('tl','zh-CN')]+[('q',t)for t in batch]
 for attempt in range(3):
  try:
   r=requests.get('https://clients5.google.com/translate_a/t',params=params,timeout=40);r.raise_for_status();out=json.loads(r.content.decode('utf-8'))
   if len(out)!=len(batch) or not all(isinstance(x,str)for x in out):raise ValueError('Unexpected translation response')
   return list(zip(batch,out))
  except Exception as e:
   if attempt==2:return [(t,None)for t in batch]
   time.sleep(1+attempt)
print('Unique text segments:',len(alltexts),'batches:',len(batches),flush=True)
failed=[]
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
 for i,result in enumerate(ex.map(translate,batches)):
  for en,zh in result:
   if zh is None:failed.append(en)
   else:cache[en]=zh
  C.write_text(json.dumps(cache,ensure_ascii=False,indent=2),encoding='utf-8')
  if i%10==0:print('Completed batches',i+1,'/',len(batches),flush=True)
def polish(s):
 # Standardize terminology without changing numeric claims or evidence qualifiers.
 for a,b in [('漫射极光','弥散极光'),('扩散极光','弥散极光'),('极光卷发','极光卷曲'),('极光卷毛','极光卷曲'),('极光丝带','极光光带'),('天光成像仪','全天空成像仪'),('全空成像仪','全天空成像仪'),('螺旋臂','螺旋臂')]:s=s.replace(a,b)
 return s
def write(name,rows):
 with (O/name).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
for name,rows in tables.items():
 out=[]
 for row in rows:
  translated=dict(row)
  for k,v in row.items():
   if k in fields:translated[k+'_zh']=polish(cache.get(v,v)) if v else ''
  out.append(translated)
 write(name.replace('.csv','_中英对照.csv'),out)
 if name in ['aurora_embedding_texts.csv','dataset_A_minimal.csv','dataset_B_literature_grounded.csv','dataset_C_full.csv','dataset_verified_only.csv']:
  primary=[]
  for row in rows:
   z=dict(row);z['description_en']=z['description'];z['description']=polish(cache.get(z['description'],z['description']));z['class_label_zh']=cache[z['class_label']];z['translation_status']='machine_translated_reference';primary.append(z)
  write(name.replace('.csv','_中文.csv'),primary)
  if name=='aurora_embedding_texts.csv':
   original=[json.loads(x)for x in(R/'aurora_embedding_texts.jsonl').read_text(encoding='utf-8').splitlines()]
   with (O/'aurora_embedding_texts_中文.jsonl').open('w',encoding='utf-8')as f:
    for en,z in zip(original,primary):
     en.update(description=z['description'],description_en=z['description_en'],class_label_zh=z['class_label_zh'],translation_status=z['translation_status']);f.write(json.dumps(en,ensure_ascii=False)+'\n')
(O/'aurora_quality_report_中文.md').write_text((R/'aurora_quality_report.md').read_text(encoding='utf-8'),encoding='utf-8')
status={'unique_segments_requested':len(alltexts),'translated_segments_in_cache':len(cache),'failed_segments':failed,'method':'Google translation endpoint, then glossary normalization; no domain expert certification','original_english_files_modified':False}
(O/'翻译状态.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
print('Finished; failed segments:',len(failed),flush=True)
