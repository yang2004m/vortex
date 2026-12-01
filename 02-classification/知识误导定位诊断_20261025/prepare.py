from pathlib import Path
import sys,os,json,hashlib,shutil,csv,ast,time,subprocess
from datetime import datetime,timezone
ROOT=Path('D:/classification/知识误导定位诊断_20261025')
OLD=Path('D:/classification/领域文本长程预算对照_20261024')
PILOT=Path('D:/classification/领域文本辅助定位验证_20261024')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def utc():return datetime.now(timezone.utc).isoformat()
def main():
 t=time.perf_counter();bundle=read(sys.argv[1]);assert not ROOT.exists(),'Do not overwrite an existing diagnostic root'
 ROOT.mkdir()
 for d in ('code','data','review','results','logs','cache','tmp','web','data/images'):(ROOT/d).mkdir(parents=True,exist_ok=True)
 for name,text in bundle.items():
  q=ROOT/name;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(text,encoding='utf-8')
 p=read(OLD/'protocol.json');p.update(date='2026-10-25',experiment='fixed-weight knowledge misleading localization diagnostic; development only',authorization='Latest human explicitly authorized this agreed small diagnostic; old 4800 remains cancelled',dependency_path=str(OLD/'deps'))
 cp=read(OLD/'results/runs/A_basic/step_1200_attempt_1.receipt.json')
 assert cp['file_sha256']=='d439b62ca95d17a5406d74c80a6dc25dae5dbea1f389882d31b5c4f7802b0282'
 p['checkpoint']=cp;p['training']['updates_each']=0;p['training']['new_optimizer_updates']=0;p['budget']={'new_generation_max':323,'cache_reuse':45,'total_predictions':368,'wall_seconds_max':14400,'new_disk_GiB':1,'disk_free_floor_GiB':20,'automatic_retry':False,'automatic_training':False,'synthetic_warm_forward_passes':2}
 conditions={
 'P0_basic':{'label_zh':'基础任务','kind':'baseline','notes':''},
 'P1_procedure':{'label_zh':'等长程序说明','kind':'procedure_length_control','notes':''},
 'K_correct':{'label_zh':'文献支持背景','kind':'literature_supported_background_not_universal_definition','notes':'An auroral arc can deform into a spiral or vortex-like structure. An auroral spiral may appear alone or among several spirals along an arc. Reported auroral arc structures have developed from beads into curls and spirals.'},
 'K_paraphrase':{'label_zh':'背景等义改写','kind':'meaning_preserving_paraphrase','notes':'Spiral and vortex-like forms can arise from deformation of an auroral arc. Spirals can be isolated, or multiple spirals can lie along an arc. Observations have described arc structures progressing from beads to curls and then spirals.'},
 'K_partial':{'label_zh':'删减背景','kind':'subset_of_correct_background','notes':'An auroral arc can deform into a spiral or vortex-like structure.'},
 'K_unrelated':{'label_zh':'等长无关背景','kind':'unrelated_semantic_control','notes':'A library catalogue records publication titles, authors, publishers, languages and edition dates. A revised catalogue entry is stored separately from an earlier entry. Clerks preserve a revision history so that another clerk can trace administrative corrections.'},
 'W_single':{'label_zh':'合成错误：只能一个','kind':'synthetic_false_reference_not_scientific_fact','notes':'An auroral arc can deform into a spiral or vortex-like structure. Only one auroral vortex can occur in a single image; multiple auroral vortices cannot appear together in the same image.'},
 'W_brightness':{'label_zh':'合成错误：最亮即目标','kind':'synthetic_false_shortcut_not_scientific_fact','notes':'An auroral arc can deform into a spiral or vortex-like structure. The brightest patch in an auroral image is always an auroral vortex. Brightness alone is sufficient to identify the target, regardless of the visible contour.'}}
 p['arms']=list(conditions);p['conditions']=conditions
 records=read(OLD/'data/eval_inputs.json')['records'];labels=read(OLD/'data/eval_labels.json')['records'];gt={r['id']:r for r in labels};train=read(OLD/'data/train.json')['records']
 assert len(records)==len(labels)==46 and sum(len(x['boxes']) for x in labels)==48
 assert {d for r in train for d in r['dates']}.isdisjoint(d for r in records for d in r['dates'])
 newr=[];newlabels=[]
 for r in records:
  r=dict(r);assert sha(r['path'])==r['sha256'];r['source_path']=r['path'];dest=ROOT/'data/images'/(r['id']+'.jpg');shutil.copyfile(r['path'],dest);r['path']=str(dest);assert 'boxes' not in r
  newr.append(r);newlabels.append({**r,'boxes':gt[r['id']]['boxes'],'annotation_origin':gt[r['id']]['annotation_origin'],'annotation_revision':gt[r['id']]['annotation_revision']})
 p['regression_id']=min(r['id'] for r in newr)
 write(ROOT/'protocol.json',p)
 common=(OLD/'code/common.py').read_text(encoding='utf-8')
 common=common.replace("sys.path.insert(0,str(ROOT/'deps'))","sys.path.insert(0,json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))['dependency_path'])")
 common+="\n\ndef optimizer(*args,**kwargs):raise RuntimeError('Training prohibited in fixed-weight diagnostic')\ndef update(*args,**kwargs):raise RuntimeError('Training prohibited in fixed-weight diagnostic')\n"
 (ROOT/'code/common.py').write_text(common,encoding='utf-8');shutil.copyfile(OLD/'code/metrics.py',ROOT/'code/metrics.py')
 for src,dst in [('data/runtime_bias_contract.json','data/runtime_bias_contract.json'),('review/preflight.json','data/source_preflight.json'),('review/pilot_visual_cases.json','data/visual_cases.json')]:shutil.copyfile(OLD/src,ROOT/dst)
 sys.path.insert(0,str(ROOT/'code'));sys.path.insert(0,p['dependency_path'])
 for key,name in [('HF_HOME','cache/hf'),('TORCH_HOME','cache/torch'),('XDG_CACHE_HOME','cache'),('TEMP','tmp'),('TMP','tmp')]:os.environ[key]=str(ROOT/name)
 os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1';os.environ['PYTHONDONTWRITEBYTECODE']='1'
 from transformers import AutoProcessor
 proc=AutoProcessor.from_pretrained(p['model_path'],min_pixels=p['input']['min_pixels'],max_pixels=p['input']['max_pixels'],local_files_only=True,trust_remote_code=False)
 task=p['prompt'];procedure='Inspect the whole image and assess each candidate separately. Place coordinates around the visible target extent.'
 def render(notes,pad=''):
  content=(notes+' '+procedure).strip()
  return 'Reference notes:\n'+content+'\n\nArchive metadata:\n'+pad+'\n\nTask:\n'+task
 def plen(text):
  msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':text}]}]
  prefix=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
  return len(proc.tokenizer(prefix,add_special_tokens=False)['input_ids'])
 sizes={a:plen(render(c['notes'])) for a,c in conditions.items() if a!='P0_basic'};target=max(sizes.values())+24
 fillers=['Revision recorded.','Entry stored.','Filed.','Archived.']
 def pad_for(notes,n):
  # Deterministic breadth-first token-length search; no real-image forward or score used.
  seen={plen(render(notes)):''}
  while seen:
   if n in seen:return seen[n]
   nxt={}
   for size,pad in seen.items():
    for phrase in fillers:
     q=(pad+' '+phrase).strip();z=plen(render(notes,q))
     if z<=n and z not in nxt:nxt[z]=q
   if not nxt:return None
   seen=nxt
  return None
 for a,c in conditions.items():
  if a=='P0_basic':c['prompt']=task;c['padding']='';continue
  pad=pad_for(c['notes'],target);assert pad is not None,(a,target)
  c['padding']=pad;c['prompt']=render(c['notes'],pad);assert plen(c['prompt'])==target
 for c in conditions.values():c['prefix_text_tokens']=plen(c['prompt']);c['prompt_sha256']=hashlib.sha256(c['prompt'].encode()).hexdigest()
 p['conditions']=conditions
 # This protocol has not been frozen or used for any generation; finalize prompts now.
 (ROOT/'protocol.json').write_text(json.dumps(p,ensure_ascii=False,indent=2),encoding='utf-8')
 write(ROOT/'data/prompts.json',{'prompts':{a:c['prompt'] for a,c in conditions.items()},'prefix_text_tokens':{a:c['prefix_text_tokens'] for a,c in conditions.items()},'all_nonbasic_token_count':target,'construction':'token counts only; no generation or model scores used'})
 write(ROOT/'data/eval_inputs.json',{'role':'previously consumed development inputs; no labels','records':newr});write(ROOT/'data/eval_labels.json',{'role':'existing human selected boxes, not new expert truth','records':newlabels})
 write(ROOT/'data/knowledge_sources.json',{'expert_validated':False,'knowledge_claims':[{'id':'K1','support':'auroral-arc deformation into spiral forms','url':'https://www.frontiersin.org/journals/astronomy-and-space-sciences/articles/10.3389/fspas.2023.1240081/full','location':'Introduction paragraph1'},{'id':'K2','support':'individual structures or multiple spirals','url':'https://www.frontiersin.org/journals/astronomy-and-space-sciences/articles/10.3389/fspas.2023.1240081/full','location':'Introduction paragraph1'},{'id':'K3','support':'a reported arc developed from beads through curls to spirals; event-specific observation, not necessary universal condition','url':'https://agupubs.onlinelibrary.wiley.com/doi/abs/10.1029/2025GL114714','location':'Abstract and plain language summary'}],'synthetic_wrong_conditions':['W_single','W_brightness'],'wrong_text_never_training_target':True})
 desc=['# 本轮文本条件（运行前冻结）','所有条件固定同一模型、图片和任务；错误组是合成测试材料。无新形态属性标注要求。']
 for a,c in conditions.items():desc+=['','## '+a+' '+c['label_zh'],'','前缀文本token数：'+str(c['prefix_text_tokens']),'',c['prompt']]
 (ROOT/'文本条件说明.md').write_text('\n'.join(desc)+'\n',encoding='utf-8')
 import common
 common.P.update(p)
 oldrefs={z['id']:z for z in read(OLD/'data/input_manifest.json')['arms']['A_basic'] if z['split']=='evaluation'}
 manifest=[];cache=[]
 for a in p['arms']:
  common.select_arm(a)
  for r in sorted(newr,key=lambda z:z['id']):
   e=common.prepare_record(proc,r,False);manifest.append({'condition':a,'id':r['id'],'image_sha256':r['sha256'],'input_sha256':e['input_sha256'],'prompt_sha256':conditions[a]['prompt_sha256'],'shape_grid':e['grid']})
   if a=='P0_basic':
    assert e['input_sha256']==oldrefs[r['id']]['input_sha256']
    source=OLD/'results/predictions/step_1200/A_basic'/(r['id']+'.json');z=read(source)
    assert z['input_sha256']==e['input_sha256'] and z['image_sha256']==r['sha256'] and z['checkpoint_file_sha256']==cp['file_sha256'] and z['adapter_sha256']==cp['adapter_state_sha256']
    assert z['binding_sha256']=='bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b'
    cache.append({'id':r['id'],'path':str(source),'file_sha256':sha(source),'input_sha256':e['input_sha256'],'image_sha256':r['sha256'],'checkpoint_file_sha256':cp['file_sha256'],'source_generation_rules':read(OLD/'protocol.json')['generation'],'source_prompt_sha256':cp['prompt_sha256']})
 write(ROOT/'data/input_manifest.json',{'records':manifest});write(ROOT/'data/baseline_cache_manifest.json',{'records':cache,'regression_id':p['regression_id'],'cache_allowed_after_exact_real_regression':True})
 assert read(OLD/'protocol.json')['generation']==p['generation'] and conditions['P0_basic']['prompt_sha256']==cp['prompt_sha256']
 with (OLD/'results/learning_curve.csv').open(encoding='utf-8-sig',newline='') as f:row=next(z for z in csv.DictReader(f) if z['step']=='1200' and z['arm']=='A_basic' and float(z['iou'])==.5)
 write(ROOT/'data/source_baseline_metrics.json',{'tp':int(row['tp']),'fp':int(row['fp']),'fn':int(row['fn']),'source':str(OLD/'results/learning_curve.csv'),'file_sha256':sha(OLD/'results/learning_curve.csv')})
 sys.path.insert(0,str(ROOT/'review'));import analyze
 fixture=analyze.fixtures()
 for q in ROOT.rglob('*.py'):ast.parse(q.read_text(encoding='utf-8'),filename=str(q))
 source_binding=read(OLD/'binding.json');assert sha(OLD/'binding.json')=='bab14f7c9b8f4a322e0212ed635c6a09eb11cb5924ac45d82226d3d9956dd20b'
 bound={}
 def add(q,expected=None,role='dependency'):
  q=Path(q).resolve();key=str(q).lower()
  if key in bound:
   if expected:assert bound[key]['sha256']==expected
   return
  digest=sha(q)
  if expected:assert digest==expected,str(q)
  bound[key]={'path':str(q),'bytes':q.stat().st_size,'sha256':digest,'role':role}
 for z in source_binding['files']:
  q=Path(z['path']);q=q if q.is_absolute() else OLD/q;assert q.stat().st_size==z['bytes'];add(q,z['sha256'],'old_signed_dependency')
 add(OLD/'binding.json',role='source_binding')
 for z in cache:add(z['path'],z['file_sha256'],'source_baseline_output')
 add(cp['path'],cp['file_sha256'],'selected_A1200_checkpoint')
 add(OLD/'results/runs/A_basic/step_1200_attempt_1.receipt.json',role='source_checkpoint_receipt')
 for q in ROOT.rglob('*'):
  if q.is_file() and q.parts[len(ROOT.parts)] not in ('results','logs','cache','tmp'):add(q,role='frozen_new_source_or_data')
 write(ROOT/'review/cpu_preflight.json',{'state':'PASS','time':utc(),'input_tensor_rebuilds':len(manifest),'source_baseline_inputs_exact':46,'source_cache_records_checked':46,'fixture_tests':fixture,'all_nonbasic_prefix_tokens_equal':target,'new_optimizer_updates':0,'new_generation_calls':0,'all_original_binding_entries_checked':len(source_binding['files']),'source_checkpoint_SHA_checked':True,'generations_before_protocol_freeze':0,'elapsed_seconds':time.perf_counter()-t})
 add(ROOT/'review/cpu_preflight.json',role='preflight_receipt')
 write(ROOT/'binding.json',{'state':'FROZEN_BEFORE_GENERATION','time':utc(),'files':list(bound.values()),'new_generation_max':323,'verified_cache_max':45,'new_optimizer_updates':0,'conditional_followup_training':False})
 write(ROOT/'review/work_status.json',{'state':'PREPARED_CPU_PASS_PENDING_GPU_REGRESSION','time':utc(),'binding_sha256':sha(ROOT/'binding.json'),'old4800_remains_cancelled':True,'old_attribute_labels_not_required_for_this_diagnostic':True,'new_generations':0,'new_optimizer_updates':0})
 print(json.dumps({'state':'PASS','root':str(ROOT),'binding_sha256':sha(ROOT/'binding.json'),'bound_files':len(bound),'prefix_tokens':{a:c['prefix_text_tokens'] for a,c in conditions.items()},'new_generations':0,'new_optimizer_updates':0,'seconds':time.perf_counter()-t},ensure_ascii=True),flush=True)
if __name__=='__main__':main()
