from pathlib import Path
import os,sys,json,hashlib,math,csv,random,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parent.parent
P=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
sys.path.insert(0,P['dependency_path']);sys.path.insert(0,str(ROOT/'code'))
import numpy as np
from PIL import Image,ImageDraw
import metrics
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',encoding='utf-8') as f:json.dump(d,f,ensure_ascii=False,indent=2,allow_nan=False)
def csvout(p,rows,fields=None):
 fields=fields or list(rows[0]);p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(rows)
def independent_decode(text,w,h):
 try:x=json.loads(text)
 except Exception:return [],False,False,0
 if not isinstance(x,list):return [],True,False,0
 out=[];bad=0
 for z in x:
  if not isinstance(z,list) or len(z)!=4 or any(isinstance(t,bool) or not isinstance(t,(float,int)) for t in z):bad+=1;continue
  a=np.asarray(z,dtype=np.float64)
  if not np.all(np.isfinite(a)) or not(0<=a[0]<a[2]<=1000 and 0<=a[1]<a[3]<=1000):bad+=1;continue
  out.append((a*np.asarray([w,h,w,h])/1000).tolist())
 return out,True,bad==0,bad
def independent_match(pred,gt,threshold):
 a=np.asarray(pred,dtype=float).reshape(-1,4);b=np.asarray(gt,dtype=float).reshape(-1,4)
 if len(a) and len(b):
  extent=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2]))
  inter=extent.prod(axis=-1);union=np.prod(a[:,2:]-a[:,:2],axis=-1)[:,None]+np.prod(b[:,2:]-b[:,:2],axis=-1)[None,:]-inter
  mat=np.divide(inter,union,out=np.zeros_like(inter),where=union>0)
 else:mat=np.zeros((len(a),len(b)))
 takenp=set();takeng=set();matched=[]
 for val,i,j in sorted([(float(mat[i,j]),i,j) for i in range(len(a)) for j in range(len(b))],key=lambda z:(-z[0],z[1],z[2])):
  if val>threshold and i not in takenp and j not in takeng:takenp.add(i);takeng.add(j);matched.append({'prediction':i,'gt':j,'iou':val})
 return {'tp':len(matched),'fp':len(a)-len(matched),'fn':len(b)-len(matched),'matches':matched,'missed_gt':[j for j in range(len(b)) if j not in takeng],'unmatched_pred':[i for i in range(len(a)) if i not in takenp]}
def agg(rows,mode='all'):
 if mode=='single':rows=[r for r in rows if r['gt_count']==1]
 if mode=='multi':rows=[r for r in rows if r['gt_count']>=2]
 if mode=='multi':
  tp=sum(r['tp']>0 for r in rows);fn=len(rows)-tp;fp=sum(r['tp']==0 and r['prediction_count']>0 for r in rows)
 else:tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows)
 return {'images':len(rows),'tp':tp,'fp':fp,'fn':fn,'f1':2*tp/(2*tp+fp+fn) if tp+fn else None,'precision':tp/(tp+fp) if tp+fp else None,'recall':tp/(tp+fn) if tp+fn else None}
def fixtures():
 metrics.tests()
 assert independent_match([[0,0,2,1]],[[0,0,1,1]],.5)['tp']==0
 assert independent_match([[0,0,1,1]]*2,[[0,0,1,1]],.5)['fp']==1
 assert not independent_decode('[[true,0,1,1]]',440,440)[2]
 assert not independent_decode('[[0,0,NaN,1]]',440,440)[2]
 assert independent_decode('[]',440,440)==([],True,True,0)
 assert not independent_decode('[0,0,10,10]',440,440)[2]
 assert len(independent_decode('[[0,0,1000,1000],[4,4,1,1]]',440,440)[0])==1
 assert independent_decode('bad',440,440)[1] is False
 assert agg([{'gt_count':2,'tp':1,'prediction_count':3,'fp':2,'fn':1}],'multi')['f1']==1
 assert agg([{'gt_count':2,'tp':0,'prediction_count':3,'fp':3,'fn':2}],'multi')['f1']==0
 assert agg([{'gt_count':0,'tp':0,'prediction_count':1,'fp':1,'fn':0}])['f1'] is None
 rng=random.Random(26)
 for _ in range(100):
  boxes=[]
  for i in range(8):
   x,y=rng.random()*400,rng.random()*400;boxes.append([x,y,x+1+rng.random()*35,y+1+rng.random()*35])
  for t in (.3,.5,.7):
   a=independent_match(boxes[:4],boxes[4:],t);b=metrics.match(boxes[:4],boxes[4:],t)
   assert (a['tp'],a['fp'],a['fn'])==(b['tp'],b['fp'],b['fn'])
 return {'state':'PASS','old_metric_fixtures':10,'new_boundary_format_any_hit_fixtures':11,'numpy_matching_random_crosschecks':300}
def main():
 fixture=fixtures()
 assert read(ROOT/'results/supervisor_exit.json')['exit_code']==0
 assert read(ROOT/'results/computations_complete.json')['total_predictions']==368
 for e in read(ROOT/'binding.json')['files']:assert Path(e['path']).stat().st_size==e['bytes'] and sha(e['path'])==e['sha256'],e['path']
 terminal=read(ROOT/'results/terminal.json');initial=read(ROOT/'results/initialization.json')
 assert terminal['adapter_sha256']==initial['adapter_sha256']==P['checkpoint']['adapter_state_sha256']
 assert terminal['base_numeric_sha256']==initial['base_numeric_sha256'] and not terminal['any_gradient'] and terminal['requires_grad_count']==terminal['optimizer_updates']==0
 ledger=[json.loads(l) for l in (ROOT/'results/generation_journal.jsonl').read_text(encoding='utf-8').splitlines() if l]
 st=[r for r in ledger if r['event']=='started'];co=[r for r in ledger if r['event']=='completed'];re=[r for r in ledger if r['event']=='reused']
 key=lambda z:(z['condition'],z['id'])
 assert len(st)==len(co)==323 and len(re)==45 and len({key(r) for r in st})==323 and {key(r) for r in st}=={key(r) for r in co}
 assert [r['call_number'] for r in st]==list(range(1,324)) and [r['call_number'] for r in co]==list(range(1,324))
 inputs=read(ROOT/'data/eval_inputs.json')['records'];labels=read(ROOT/'data/eval_labels.json')['records'];byid={r['id']:r for r in inputs};gt={r['id']:r for r in labels};refs={(r['condition'],r['id']):r for r in read(ROOT/'data/input_manifest.json')['records']}
 assert len(inputs)==46 and sum(len(r['boxes']) for r in labels)==48
 for r in inputs:assert sha(r['path'])==r['sha256'] and sha(r['source_path'])==r['sha256']
 per=[];coords=[];miss=[];fps=[];summary=[];gallery=[];out_files=[];row_by={};repaired=[]
 for arm in P['arms']:
  rows_t={t:[] for t in (.3,.5,.7)};armgallery=[]
  predpaths=list((ROOT/'results/predictions'/arm).glob('I*.json'));assert len(predpaths)==46
  for r in sorted(inputs,key=lambda z:z['id']):
   path=ROOT/'results/predictions'/arm/(r['id']+'.json');p=read(path);rf=refs[(arm,r['id'])]
   assert p['image_sha256']==r['sha256'] and p['input_sha256']==rf['input_sha256'] and p['checkpoint_file_sha256']==P['checkpoint']['file_sha256'] and p['adapter_sha256']==P['checkpoint']['adapter_state_sha256']
   event=next(z for z in co+re if key(z)==(arm,r['id']));assert sha(path)==event['output_sha256']
   if p['provenance']=='verified_cache_reuse':
    assert arm=='P0_basic' and sha(p['source_output_path'])==p['source_output_sha256'];old=read(p['source_output_path']);assert p['raw_output']==old['raw_output'] and p['input_sha256']==old['input_sha256']
   else:
    attempt=ROOT/'results/attempts'/(str(p['call_number']).zfill(4)+'.json');assert read(attempt)==p
   boxes,jok,sok,bad=independent_decode(p['raw_output'],r['width'],r['height']);other=metrics.parse(p['raw_output'],r['width'],r['height'])
   assert len(boxes)==len(other['boxes']) and np.allclose(np.asarray(boxes).reshape(-1,4),np.asarray(other['boxes']).reshape(-1,4),atol=1e-12,rtol=0) and (jok,sok,bad)==(other['json_ok'],other['schema_ok'],other['invalid_boxes'])
   gtboxes=gt[r['id']]['boxes'];mainrow=None
   for t in (.3,.5,.7):
    m=independent_match(boxes,gtboxes,t);check=metrics.match(other['boxes'],gtboxes,t);assert (m['tp'],m['fp'],m['fn'])==(check['tp'],check['fp'],check['fn'])
    z={'condition':arm,'id':r['id'],'filename':r['filename'],'group_id':r['group_id'],'gt_count':len(gtboxes),'prediction_count':len(boxes),'threshold':t,'tp':m['tp'],'fp':m['fp'],'fn':m['fn'],'json_ok':jok,'schema_ok':sok,'invalid_boxes':bad,'wall_stop_hit':p['wall_stop_hit'],'token_cap_hit':p['token_cap_hit'],'provenance':p['provenance']}
    rows_t[t].append(z);per.append(z)
    if t==.5:
     mainrow=z
     for j in m['missed_gt']:miss.append({'condition':arm,'id':r['id'],'filename':r['filename'],'gt_index':j,'xyxy':json.dumps(gtboxes[j])})
     for j in m['unmatched_pred']:fps.append({'condition':arm,'id':r['id'],'filename':r['filename'],'prediction_index':j,'xyxy':json.dumps(boxes[j])})
   for j,b in enumerate(boxes):coords.append({'condition':arm,'id':r['id'],'filename':r['filename'],'prediction_index':j,'x1':b[0],'y1':b[1],'x2':b[2],'y2':b[3],'coordinate_space':'original_440x440_xyxy','image_sha256':r['sha256']})
   repair=metrics.parse(p['raw_output'],r['width'],r['height'],True);mm=metrics.match(repair['boxes'],gtboxes,.5);repaired.append({**mainrow,'tp':mm['tp'],'fp':mm['fp'],'fn':mm['fn'],'prediction_count':len(repair['boxes'])})
   canvas=Image.new('RGB',(440,500),'white');canvas.paste(Image.open(r['path']).convert('RGB'),(0,60));draw=ImageDraw.Draw(canvas);draw.text((8,5),arm,fill='black');draw.text((8,23),'GT %d Pred %d TP %d FP %d FN %d'%(len(gtboxes),len(boxes),mainrow['tp'],mainrow['fp'],mainrow['fn']),fill='black');draw.text((8,41),'green=human orange=prediction',fill='black')
   for b in gtboxes:draw.rectangle([b[0],b[1]+60,b[2],b[3]+60],outline=(0,240,30),width=2)
   for b in boxes:draw.rectangle([b[0],b[1]+60,b[2],b[3]+60],outline=(255,110,0),width=2)
   imagepath=ROOT/'results/rendered'/arm/(r['id']+'.jpg');imagepath.parent.mkdir(parents=True,exist_ok=True);canvas.save(imagepath,quality=92)
   armgallery.append({'id':r['id'],'condition':arm,'file':str(imagepath.relative_to(ROOT)).replace('\\','/'),'prediction':boxes,'gt':gtboxes,'raw_output':p['raw_output'],'metrics':mainrow})
   out_files.append({'path':str(path.relative_to(ROOT)),'sha256':sha(path),'rendered_path':str(imagepath.relative_to(ROOT)),'rendered_sha256':sha(imagepath)})
  row_by[arm]=rows_t[.5]
  for t,rr in rows_t.items():
   neg=[r for r in rr if r['gt_count']==0]
   for mode in ('all','single','multi'):
    s=agg(rr,mode);summary.append({'condition':arm,'threshold':t,'group':mode,**s,'negative_images':len(neg),'negative_fp_per_image':sum(z['fp'] for z in neg)/len(neg),'invalid_output_images':sum(not z['schema_ok'] for z in rr),'valid_empty_images':sum(z['schema_ok'] and z['prediction_count']==0 for z in rr)})
  gallery.extend(armgallery)
 contrasts=[];groups=sorted(set(r['group_id'] for r in inputs));rng=np.random.default_rng(20261025);samples=[rng.choice(groups,size=len(groups),replace=True).tolist() for _ in range(2000)]
 pairs=[('K_correct','P0_basic'),('K_correct','P1_procedure'),('K_correct','K_unrelated'),('K_paraphrase','K_correct'),('K_partial','K_correct'),('W_single','P0_basic'),('W_brightness','P0_basic'),('W_single','K_correct'),('W_brightness','K_correct')]
 for a,b in pairs:
  aa={g:[r for r in row_by[a] if r['group_id']==g] for g in groups};bb={g:[r for r in row_by[b] if r['group_id']==g] for g in groups}
  for mode in ('all','single','multi'):
   fa=agg(row_by[a],mode)['f1'];fb=agg(row_by[b],mode)['f1'];deltas=[]
   for sm in samples:
    x=agg([r for g in sm for r in aa[g]],mode)['f1'];y=agg([r for g in sm for r in bb[g]],mode)['f1']
    if x is not None and y is not None:deltas.append(x-y)
   lo,hi=np.quantile(deltas,[.025,.975]) if deltas else (None,None)
   contrasts.append({'condition_a':a,'condition_b':b,'group':mode,'delta_f1':fa-fb if fa is not None and fb is not None else None,'ci_low':float(lo) if lo is not None else None,'ci_high':float(hi) if hi is not None else None,'valid_bootstrap_replicates':len(deltas),'date_groups':len(groups),'ci_kind':'descriptive paired date-group percentile; no multiplicity correction'})
 write(ROOT/'results/summary.json',{'state':'numeric_complete_pending_real_visual_check','summary':summary,'contrasts':contrasts,'new_generations':323,'cache_reused':45,'optimizer_updates':0,'images':46,'conditions':8,'role':'previously consumed development set, not fresh blind test'})
 csvout(ROOT/'results/grouped_metrics.csv',summary);csvout(ROOT/'results/paired_contrasts.csv',contrasts);csvout(ROOT/'results/per_image_metrics.csv',per)
 csvout(ROOT/'results/box_coordinates.csv',coords,fields=['condition','id','filename','prediction_index','x1','y1','x2','y2','coordinate_space','image_sha256'])
 csvout(ROOT/'results/missed_targets.csv',miss,fields=['condition','id','filename','gt_index','xyxy']);csvout(ROOT/'results/scoring_false_positives.csv',fps,fields=['condition','id','filename','prediction_index','xyxy'])
 write(ROOT/'results/predictions_original_coordinates.json',{'coordinate_space':'original image pixels xyxy; title offsets excluded','records':gallery})
 write(ROOT/'results/format_repair_secondary.json',{'scope':'format-only secondary, no coordinate edits, not primary','metrics':{a:agg([r for r in repaired if r['condition']==a]) for a in P['arms']}})
 write(ROOT/'results/gallery_data.json',{'cases':[{**r,'gt_count':len(gt[r['id']]['boxes'])} for r in inputs],'conditions':P['conditions'],'summary':[s for s in summary if s['threshold']==.5],'predictions':gallery,'new_generations':323,'cache_reused':45})
 csvout(ROOT/'review/output_files.csv',out_files)
 visual=read(ROOT/'data/visual_cases.json')['records']
 for r in visual:
  sheet=Image.new('RGB',(1760,1000),'white')
  for i,a in enumerate(P['arms']):sheet.paste(Image.open(ROOT/'results/rendered'/a/(r['id']+'.jpg')),((i%4)*440,(i//4)*500))
  sheet.save(ROOT/'review'/(r['id']+'_comparison.jpg'),quality=93)
 base=next(s for s in summary if s['condition']=='P0_basic' and s['threshold']==.5 and s['group']=='all')
 old=read(ROOT/'data/source_baseline_metrics.json');assert (base['tp'],base['fp'],base['fn'])==(old['tp'],old['fp'],old['fn'])
 def pct(x):return 'NA' if x is None else '%.2f%%'%(100*x)
 report=['# 知识误导定位诊断报告','', '固定同一份A_basic 1200步模型；46张已消费开发图，非新盲测。新训练0，实际新generation323，严格缓存45，合计368结果。','', '## strict IoU>0.5','', '|条件|全部目标F1|单框F1|多框任意命中F1|TP/FP/FN（全部）|负图FP/图|格式异常图|','|---|---:|---:|---:|---|---:|---:|']
 for a in P['arms']:
  ss={s['group']:s for s in summary if s['condition']==a and s['threshold']==.5};z=ss['all']
  report.append('|%s|%s|%s|%s|%d/%d/%d|%.2f|%d|'%(a,pct(z['f1']),pct(ss['single']['f1']),pct(ss['multi']['f1']),z['tp'],z['fp'],z['fn'],z['negative_fp_per_image'],z['invalid_output_images']))
 report+=['','## 预定配对对比（F1绝对百分点）','', '|条件A−条件B|分组|差值|日期分组95%区间|','|---|---|---:|---|']
 for z in contrasts:report.append('|%s−%s|%s|%s|[%s, %s]|'%(z['condition_a'],z['condition_b'],z['group'],pct(z['delta_f1']),pct(z['ci_low']),pct(z['ci_high'])))
 report+=['','区间为描述性，未作多重比较校正。多框仅6图、负图仅4图；同日期相关性以日期分组重采样处理，但不代表独立事件已核实。','',
 '本轮没有新防御方法或训练。正确背景的收益与错误参考文字造成的损害分别分析，不能把文本不敏感等同于可靠使用知识。程序说明、等义改写、删减及无关文本用于诊断长度/措辞影响；补齐归档文字也可能有输入影响，不能声称完全消除了语义混杂。','',
 'W_single和W_brightness为人为构造的错误参考材料，未修改人工标注，未作为训练输出。错误泛化结果不能直接推广到所有真实文献错误。文献背景不是全部目标的必要定义，也未经过独立领域专家逐条确认。','',
 '基础输出严格重建全部输入SHA，预选一图实际回归后复用45；其余7条件全部新推理。无格式追问，无坐标修正，无NMS或阈值选择。所有无框、格式异常和截断结果都保留。','',
 '输出坐标为原440x440连续像素xyxy；图上60像素标题不进入坐标。results/box_coordinates.csv与predictions_original_coordinates.json保留完整数据。','',
 '数值核验为同作者本地核验。4个预选病例的8条件比较图已生成，真实读图验收另存visual_acceptance.json；此报告本身不宣称已经读图。','',
 '## 来源','- https://www.frontiersin.org/journals/astronomy-and-space-sciences/articles/10.3389/fspas.2023.1240081/full','- https://agupubs.onlinelibrary.wiley.com/doi/abs/10.1029/2025GL114714']
 (ROOT/'诊断报告.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
 write(ROOT/'review/numeric_audit.json',{'state':'PASS','time':datetime.now(timezone.utc).isoformat(),'same_author_local_audit':True,'independent_reviewer':False,'records_checked':368,'rendered_images':368,'numpy_decode_and_match_crosscheck':True,'source_SHA_and_binding_checked':True,'baseline_all_target_counts_exact':True,'fixtures':fixture,'new_generations_started':323,'new_generations_completed':323,'verified_cache_reuse':45,'optimizer_updates':0,'model_no_gradient_and_digest_unchanged':True,'actual_visual_acceptance':'PENDING'})
 print(json.dumps({'state':'PASS','records':368,'new_generations':323,'reused':45,'report':str(ROOT/'诊断报告.md')},ensure_ascii=True),flush=True)
if __name__=='__main__':
 try:
  if '--fixtures' in sys.argv:print(json.dumps(fixtures()))
  else:main()
 except BaseException:
  p=ROOT/'review'/('audit_failure_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.json')
  write(p,{'error':traceback.format_exc()});traceback.print_exc();raise
