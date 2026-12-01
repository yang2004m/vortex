import csv,json,shutil,collections,hashlib,re
from pathlib import Path
R=Path(__file__).parent;V1=R.parent/'aurora_morphology_kb'
def read(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def write(name,rows,fields=None):
 with(R/name).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader();w.writerows(rows)
def dump(name,x):(R/name).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
for name in ['aurora_literature.csv','selected_literature.csv','aurora_morphology_knowledge.csv','literature_screening_audit.csv','aurora_temporal_knowledge.csv','aurora_physical_knowledge.csv']:
 shutil.copyfile(V1/name,R/name)
old=read(V1/'aurora_embedding_texts.csv');known={x['knowledge_id']:x for x in read(V1/'aurora_morphology_knowledge.csv')}
keep={f'T{i:03d}'for i in [1,3,4,5,6,8,9,11,12,13,14,15,16,17,18,20,74,31,32,33,35,36,38,41,42,45,47,51,52,53,61,62,63,64,65,66,67,68,69,70]}
reviews=[];core=[]
for t in old:
 sub=t['morphology_subtype'];sel=t['text_id']in keep
 if sel:
  role='positive_region' if t['class_label']=='Vortex' else ('hard_negative_region' if sub=='H' else 'context')
  reason='保留局部几何或空间关系；仍需真实图像检验。' if role=='positive_region' else ('仅保留条件困难负例原型；没有图像审核，不赋予已确认负类。' if sub=='H' else '改为周边形态背景；不能由arc或diffuse推导局部无涡旋。')
 elif sub=='V3':role='annotation_guidance';reason='移出Embedding核心：存在标签判断、歧义或折叠定义；纯视觉版本另见U01。'
 else:role='archive';reason='保留溯源但移出精简集：与同母知识条目重复，或偏整体语义／形态定义，局部定位增益未经验证。'
 reviews.append(dict(text_id=t['text_id'],original_description=t['description'],original_class_label=t['class_label'],decision='retain_candidate'if sel else 'exclude_from_core',new_role=role,negative_status='unknown',review_reason_zh=reason,reviewer='LLM_text_audit',image_reviewed=False,domain_expert_reviewed=False))
 if sel:core.append(dict(**t,grounding_role=role,scope='specified_visible_region',candidate_polarity='positive'if role=='positive_region'else('negative_prototype'if role=='hard_negative_region'else 'context'),negative_status='unknown',image_verified=False,expert_verified=False,scientific_validation='pending',audit_reason_zh=reason))
assert len(core)==40
write('v01_text_review_all80.csv',reviews);write('curated_v01_core40.csv',core)
nodes=[];texts=[]
for spec in json.loads((R/'region_specs.json').read_text(encoding='utf-8')):
 nid,role,sub,parents,dim,en,zh,rule,rulezh=spec;pids=';'.join(sorted({known[k]['paper_id']for k in parents.split(';')}))
 node=dict(node_id=nid,grounding_role=role,morphology_subtype=sub,discriminative_dimension=dim,visual_description=en,visual_description_zh=zh,annotation_rule=rule,annotation_rule_zh=rulezh,parent_knowledge_ids=parents,source_paper_ids=pids,evidence_level='operational_design_based_on_foundational_definition',independent_literature_fact=False,needs_manual_review=True,image_validated=False,expert_validated=False)
 nodes.append(node)
 for typ,desc,desczh in [('visual',en,zh),('instruction','Locate or assess the region described here: '+en+' '+rule,'定位或检查以下描述的区域：'+zh+rulezh)]:
  texts.append(dict(text_id='G_'+nid+'_'+typ,node_id=nid,grounding_role=role,morphology_subtype=sub,text_type=typ,description=desc,description_zh=desczh,include_in_embedding_baseline=typ=='visual',source_type='D',parent_knowledge_ids=parents,source_paper_ids=pids,scope='candidate_region',candidate_polarity='positive'if nid.startswith('P')else('negative_prototype'if nid.startswith('H')else('ambiguous'if nid.startswith('U')else 'context_or_guidance')),negative_status='unknown',image_verified=False,expert_verified=False,needs_manual_review=True))
write('morphology_operational_nodes.csv',nodes);write('grounding_texts_all.csv',texts)
with(R/'grounding_texts_all.jsonl').open('w',encoding='utf-8')as f:
 for t in texts:f.write(json.dumps(t,ensure_ascii=False)+'\n')
write('embedding_visual_descriptions.csv',[t for t in texts if t['text_type']=='visual'])
write('grounding_instructions.csv',[t for t in texts if t['text_type']=='instruction'])
write('hard_negative_candidates.csv',[t for t in texts if t['text_type']=='visual'and t['grounding_role']=='hard_negative_region'])
write('boundary_guidance.csv',[n for n in nodes if n['grounding_role']=='boundary_guidance'])
assert len(nodes)==32 and len(texts)==64
assert len({t['description']for t in texts})==64
assert all(k in known for n in nodes for k in n['parent_knowledge_ids'].split(';'))
dump('build_stats.json',dict(v01_audited=80,v01_selected=40,operational_nodes=len(nodes),new_independent_scientific_facts=0,grounding_texts=len(texts),visual_descriptions=32,instructions=32,roles=dict(collections.Counter(n['grounding_role']for n in nodes)),confirmed_negative_images=0,model_experiment_run=False))
print('Built 40 curated records, 32 operational nodes, 64 separated visual/instruction texts.')
