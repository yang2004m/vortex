from pathlib import Path
import json,sys,shutil,hashlib,os,time
from datetime import datetime,timezone
R=Path('D:/classification/知识误导定位诊断_20261025')
def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sh(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def wr(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
assert not (R/'results/generation_journal.jsonl').exists() and not (R/'results/run.claim').exists()
history=R/'review/setup_history/pre_generation_revision0';history.mkdir(parents=True)
names=['binding.json','protocol.json','data/prompts.json','data/input_manifest.json','review/cpu_preflight.json','review/work_status.json','文本条件说明.md']
for n in names:
 q=history/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(R/n,q)
p=rd(R/'protocol.json');sys.path.insert(0,p['dependency_path']);sys.path.insert(0,str(R/'code'))
for key,name in [('HF_HOME','cache/hf'),('TORCH_HOME','cache/torch'),('XDG_CACHE_HOME','cache'),('TEMP','tmp'),('TMP','tmp')]:os.environ[key]=str(R/name)
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
from transformers import AutoProcessor
proc=AutoProcessor.from_pretrained(p['model_path'],min_pixels=p['input']['min_pixels'],max_pixels=p['input']['max_pixels'],local_files_only=True,trust_remote_code=False)
sentences=['Archive entries have stable identifiers.','Revision logs preserve earlier versions.','The registry stores administrative dates.','Catalogue records retain their provenance.','Each entry can carry a short title.','Records can be sorted by identifier.','Printed copies are filed by accession number.','A catalogue entry may have several editions.','The archive maintains a local index.','Notes are stored separately from main entries.','The entry is filed.','The record is stored.','A clerk maintains the catalogue.','Changes are entered in a revision log.','A title is recorded for each publication.','An edition date belongs to its catalogue entry.','Older catalogue versions remain available.','Administrative notes document catalogue revisions.','Records identify publications rather than their contents.','A local catalogue may contain printed publications.']
procedure='Inspect the whole image and assess each candidate separately. Place coordinates around the visible target extent.'
def render(notes,pad):return 'Reference notes:\n'+(notes+' '+procedure).strip()+'\n\nArchive metadata:\n'+pad+'\n\nTask:\n'+p['prompt']
def plen(text):
 m=[{'role':'user','content':[{'type':'image'},{'type':'text','text':text}]}]
 return len(proc.tokenizer(proc.apply_chat_template(m,tokenize=False,add_generation_prompt=True),add_special_tokens=False)['input_ids'])
target=157
for a,c in p['conditions'].items():
 if a=='P0_basic':continue
 options={plen(render(c['notes'],'')):''}
 for phrase in sentences:
  newer=dict(options)
  for n,pad in options.items():
   text=(pad+' '+phrase).strip();count=plen(render(c['notes'],text))
   if count<=target and count not in newer:newer[count]=text
  options=newer
 assert target in options,(a,sorted(options))
 c['padding']=options[target];c['prompt']=render(c['notes'],c['padding']);c['prefix_text_tokens']=plen(c['prompt']);c['prompt_sha256']=hashlib.sha256(c['prompt'].encode()).hexdigest()
 assert c['prefix_text_tokens']==target and all(c['padding'].count(x)<=1 for x in sentences)
wr(R/'protocol.json',p);wr(R/'data/prompts.json',{'prompts':{a:c['prompt'] for a,c in p['conditions'].items()},'prefix_text_tokens':{a:c['prefix_text_tokens'] for a,c in p['conditions'].items()},'all_nonbasic_token_count':target,'construction':'complete nonrepeating neutral archive sentences; token counts only; no generations or scores'})
import common
common.P.update(p)
records=rd(R/'data/eval_inputs.json')['records'];manifest=[]
for a in p['arms']:
 common.select_arm(a)
 for r in records:
  e=common.prepare_record(proc,r,False);manifest.append({'condition':a,'id':r['id'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'prompt_sha256':p['conditions'][a]['prompt_sha256'],'shape_grid':e['grid']})
wr(R/'data/input_manifest.json',{'records':manifest})
desc=['# 本轮文本条件（运行前冻结）','所有条件固定同一模型、图片和任务；错误组是合成测试材料。归档补齐句子完整且每条最多出现一次，不使用大量重复填充。']
for a,c in p['conditions'].items():desc+=['','## '+a+' '+c['label_zh'],'','前缀文本token数：'+str(c['prefix_text_tokens']),'',c['prompt']]
(R/'文本条件说明.md').write_text('\n'.join(desc)+'\n',encoding='utf-8')
pre=rd(R/'review/cpu_preflight.json');pre.update(pre_generation_design_revision=1,additional_input_rebuilds=368,nonrepeating_complete_padding=True,new_generation_calls=0,new_optimizer_updates=0)
wr(R/'review/cpu_preflight.json',pre)
wr(R/'review/pre_generation_revision_receipt.json',{'state':'PASS','time':datetime.now(timezone.utc).isoformat(),'reason':'Replace repetitive length filler with complete nonrepeating neutral sentences before any generation','previous_binding_sha256':sh(history/'binding.json'),'old_artifacts_preserved':names,'training_updates':0,'generation_calls':0,'images_checkpoint_conditions_budget_unchanged':True,'all_nonbasic_tokens':157,'additional_input_rebuilds':368})
old=rd(history/'binding.json');by={e['path'].lower():dict(e) for e in old['files']}
for q in R.rglob('*'):
 if q.is_file() and q.parts[len(R.parts)] not in ('results','logs','tmp','cache') and q!=R/'binding.json':
  key=str(q).lower();by[key]={'path':str(q),'bytes':q.stat().st_size,'sha256':sh(q),'role':'frozen_new_source_or_data'}
wr(R/'binding.json',{**old,'time':datetime.now(timezone.utc).isoformat(),'files':list(by.values()),'pre_generation_revision':1})
wr(R/'review/work_status.json',{'state':'PREPARED_CPU_PASS_PENDING_GPU_REGRESSION','time':datetime.now(timezone.utc).isoformat(),'binding_sha256':sh(R/'binding.json'),'old4800_remains_cancelled':True,'old_attribute_labels_not_required_for_this_diagnostic':True,'new_generations':0,'new_optimizer_updates':0})
print(json.dumps({'state':'PASS','binding_sha256':sh(R/'binding.json'),'bound_files':len(by),'new_generations':0,'new_optimizer_updates':0}))

