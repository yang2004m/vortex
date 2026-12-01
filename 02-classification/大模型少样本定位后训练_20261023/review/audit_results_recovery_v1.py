from pathlib import Path
import os,sys,json,csv,hashlib,math,time,re
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'deps'))
for k,n in [('TEMP','tmp'),('TMP','tmp'),('HF_HOME','cache/hf'),('TORCH_HOME','cache/torch')]:os.environ[k]=str(ROOT/n)
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def tensorsha(t):
 a=t.detach().cpu().contiguous();h=hashlib.sha256();h.update(str(a.dtype).encode());h.update(str(tuple(a.shape)).encode());h.update(a.view(torch.uint8).numpy().tobytes());return h.hexdigest()
def statesha(s):
 h=hashlib.sha256()
 for k in sorted(s):h.update(k.encode());h.update(tensorsha(s[k]).encode())
 return h.hexdigest()
def writecsv(path,rows):
 if not rows:return
 with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def parse(raw,r,lenient=False):
 s=raw.strip();adjust=[]
 if lenient and s.startswith('```'):
  s=re.sub(r'^```(?:json)?\s*|\s*```$','',s).strip();adjust.append('removed_code_fence')
 try:x=json.loads(s)
 except Exception as e:return [],['invalid_json'],adjust
 numeric=lambda v:isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
 if lenient and isinstance(x,list) and len(x)==4 and all(numeric(v) for v in x):x=[x];adjust.append('wrapped_single_flat_box')
 if not isinstance(x,list):return [],['top_level_not_array'],adjust
 boxes=[];invalid=[]
 for i,b in enumerate(x):
  if not isinstance(b,list) or len(b)!=4 or not all(numeric(v) for v in b):invalid.append('box_'+str(i)+'_schema');continue
  if not (0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000):invalid.append('box_'+str(i)+'_coordinates');continue
  boxes.append([b[0]*r['width']/1000,b[1]*r['height']/1000,b[2]*r['width']/1000,b[3]*r['height']/1000])
 return boxes,invalid,adjust
def iou(a,b):
 w=max(0,min(a[2],b[2])-max(a[0],b[0]));h=max(0,min(a[3],b[3])-max(a[1],b[1]));inter=w*h;den=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
 return inter/den if den>0 else 0.0
def match(pred,gt,thr):
 mat=[[iou(a,b) for b in gt] for a in pred];pairs=sorted([(v,i,j) for i,row in enumerate(mat) for j,v in enumerate(row)],key=lambda x:(-x[0],x[1],x[2]));pi=set();gi=set();hits=[]
 for v,i,j in pairs:
  if v<=thr:break
  if i not in pi and j not in gi:pi.add(i);gi.add(j);hits.append({'prediction_index':i,'gt_index':j,'iou':v})
 return {'tp':len(hits),'fp':len(pred)-len(hits),'fn':len(gt)-len(hits),'matches':hits,'fn_gt_indices':[j for j in range(len(gt)) if j not in gi],'fp_prediction_indices':[i for i in range(len(pred)) if i not in pi],'iou_matrix':mat}
def pooled(rows):
 tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows);den=2*tp+fp+fn
 return {'images':len(rows),'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0.0,'recall':tp/(tp+fn) if tp+fn else None,'f1':2*tp/den if tp+fn and den else None}

def main():
 p=read(ROOT/'protocol.json');binding=read(ROOT/'binding.json')
 for x in binding['files']:assert sha(ROOT/x['path'])==x['sha256'],x['path']
 records=read(ROOT/'data/legacy39.json')['records'];byid={r['id']:r for r in records};assert len(byid)==39 and sum(len(r['boxes']) for r in records)==45
 for r in records:assert sha(r['path'])==r['sha256']
 lock=read(ROOT/'results/finals.lock.json');assert lock['optimizer_updates']==180 and lock['generation_calls_before_lock']==0
 journal=[json.loads(line) for line in (ROOT/'results/optimizer_journal.jsonl').read_text(encoding='utf-8').splitlines()]
 started=[r for r in journal if r['event']=='started'];done=[r for r in journal if r['event']=='completed'];assert len(started)==len(done)==180
 end=read(ROOT/'results/eval_status.json');assert end['generation_calls_started']==end['generation_calls_completed']==78
 diag=read(ROOT/'review/mode_transition_diagnostic.json');assert diag['state']=='readonly_mode_transition_pass' and len(diag['outcomes'])==3 and all(o['all_values_exactly_preserved'] and o['no_other_frozen_state_changed'] and o['canonical_train_digest_restored_exact'] for o in diag['outcomes'])
 assert read(ROOT/'results/evaluation_exit.json')['exit_code']==1  # preserve the original failed terminal guard; numerical recovery is separate.
 adapter_keys=None;train_audits=[]
 for fold in range(3):
  tr=read(ROOT/('data/train_fold_'+str(fold)+'.json'))['records'];te=read(ROOT/('data/eval_fold_'+str(fold)+'.json'))['records'];assert all('boxes' not in r for r in te)
  groups=set(r['group_id'] for r in te);assert all(r['group_id'] not in groups and r['fold']!=fold for r in tr)
  assert {r['id'] for r in tr}=={r['id'] for r in records if r['fold']!=fold}
  plan=read(ROOT/('data/plan_fold_'+str(fold)+'.json'))['ids_by_update'];inp={r['id']:r for r in read(ROOT/('results/fold_'+str(fold)+'/input_manifest.json'))['records']}
  begin=sorted([r for r in started if r['fold']==fold],key=lambda x:x['step']);complete=sorted([r for r in done if r['fold']==fold],key=lambda x:x['step'])
  assert len(begin)==len(complete)==60
  for i,(a,b) in enumerate(zip(begin,complete),1):
   assert a['step']==b['step']==i and a['ids']==b['ids']==plan[i-1]
   assert a['groups']==[byid[z]['group_id'] for z in a['ids']]
   assert all(byid[z]['group_id'] not in groups for z in a['ids'])
   assert a['input_sha256']==[inp[z]['input_sha256'] for z in a['ids']]
   assert math.isfinite(b['loss']) and math.isfinite(b['grad_norm']) and b['nonzero_gradient_tensors']>0 and b['amp_scale']==128
  f=next(x for x in lock['finals'] if x['fold']==fold);assert sha(f['path'])==f['file_sha256']
  c=torch.load(f['path'],map_location='cpu',weights_only=False);assert c['fold']==fold and c['step']==60 and c['frozen_state_sha256']==lock['frozen_state_sha256'] and c['initial_adapter_sha256']==lock['initial_adapter_sha256']
  a=c['adapter'];assert statesha(a)==f['adapter_state_sha256']
  if adapter_keys is None:adapter_keys=set(a)
  assert len(a)==144 and set(a)==adapter_keys and all('.lora_' in n and '.language_model.' in n for n in a)
  assert all(torch.isfinite(v).all() and v.dtype==torch.float32 for v in a.values())
  assert c['order_sha256']==sha(ROOT/('data/plan_fold_'+str(fold)+'.json'))
  st=read(ROOT/('results/fold_'+str(fold)+'/run_status.json'));assert st['base_unchanged'] and st['updates']==60
  train_audits.append({'fold':fold,'train_images':len(tr),'heldout_images':len(te),'updates':60,'sample_forwards':240,'adapter_tensors':144,'final_cpu_reload_finite_pass':True,'first5_mean_loss':float(np.mean([z['loss'] for z in complete[:5]])),'last5_mean_loss':float(np.mean([z['loss'] for z in complete[-5:]])),'peak_reserved_MiB':st['peak_reserved_MiB']});del c,a
 rows=read(ROOT/'review/recovered_raw_predictions.json')['records'];assert len(rows)==78
 assert {(r['arm'],r['id']) for r in rows}=={(arm,r['id']) for arm in ['raw_qwen','sft_qwen'] for r in records}
 for r in rows:
  actual=read(ROOT/('results/predictions/'+r['arm']+'_'+r['id']+'.json'));assert actual==r
  assert r['image_sha256']==byid[r['id']]['sha256'] and r['fold']==byid[r['id']]['fold'] and r['grid']==[[1,28,28]]
  assert not r['wall_stop_hit'] and not r['token_cap_hit'],'Truncation or timeout requires explicit failure review'
  if r['arm']=='sft_qwen':assert r['final_file_sha256']==next(f['file_sha256'] for f in lock['finals'] if f['fold']==r['fold'])
 for ident in byid:
  pair=[r for r in rows if r['id']==ident];assert pair[0]['input_sha256']==pair[1]['input_sha256']
 old=read(ROOT/'data/dedicated448_seed26_reference.json');assert sha(old['source_path'])==old['source_sha256']
 scored=[];secondary=[];metrics=[];misses=[];fps=[]
 for arm in ['raw_qwen','sft_qwen','dedicated448_seed26']:
  src=[r for r in rows if r['arm']==arm] if arm!='dedicated448_seed26' else old['records']
  for r in src:
   gt=byid[r['id']]
   if arm=='dedicated448_seed26':pred=[[b[k] for k in ['x1','y1','x2','y2']] for b in r['predictions_native']];errors=[];adjust=[]
   else:pred,errors,adjust=parse(r['raw_output'],gt,False)
   out={'arm':arm,'id':gt['id'],'filename':Path(gt['path']).name,'fold':gt['fold'],'group_id':gt['group_id'],'predictions_original_xyxy':pred,'gt_original_xyxy':gt['boxes'],'format_errors':errors,**match(pred,gt['boxes'],0.5)};scored.append(out)
   if arm!='dedicated448_seed26':
    alt,err,adj=parse(r['raw_output'],gt,True);secondary.append({'arm':arm,'id':gt['id'],'format_adjustments':adj,'format_errors':err,**match(alt,gt['boxes'],0.5)})
   for j in out['fn_gt_indices']:
    best=max([iou(a,gt['boxes'][j]) for a in pred],default=0)
    misses.append({'arm':arm,'filename':out['filename'],'id':gt['id'],'fold':gt['fold'],'gt_index':j,'best_iou':best,'reason':'no_output_box' if not pred else 'no_box_passes_strict_IoU_0.5','gt_xyxy':json.dumps(gt['boxes'][j])})
   for j in out['fp_prediction_indices']:fps.append({'arm':arm,'filename':out['filename'],'id':gt['id'],'fold':gt['fold'],'prediction_index':j,'pred_xyxy':json.dumps(pred[j]),'best_iou':max([iou(pred[j],b) for b in gt['boxes']],default=0),'interpretation':'unmatched against historical provided boxes; not expert-confirmed natural false object'})
  chosen=[r for r in scored if r['arm']==arm];metrics.append({'arm':arm,'format_rule':'strict','iou_threshold':0.5,**pooled(chosen),'invalid_output_images':sum(bool(r['format_errors']) for r in chosen)})
  for thr in [0.3,0.7]:metrics.append({'arm':arm,'format_rule':'strict','iou_threshold':thr,**pooled([match(r['predictions_original_xyxy'],r['gt_original_xyxy'],thr) for r in chosen]),'invalid_output_images':sum(bool(r['format_errors']) for r in chosen)})
  if arm!='dedicated448_seed26':metrics.append({'arm':arm,'format_rule':'format_only_repair','iou_threshold':0.5,**pooled([r for r in secondary if r['arm']==arm]),'invalid_output_images':sum(bool(r['format_errors']) for r in secondary if r['arm']==arm)})
 ref=next(r for r in metrics if r['arm']=='dedicated448_seed26' and r['iou_threshold']==0.5);assert [ref[k] for k in ['tp','fp','fn']]==[32,9,13]
 fold_metrics=[{'arm':arm,'fold':fold,**pooled([r for r in scored if r['arm']==arm and r['fold']==fold])} for arm in ['raw_qwen','sft_qwen','dedicated448_seed26'] for fold in range(3)]
 dump(ROOT/'results/scored_predictions.json',{'records':scored,'supplementary_format_only':secondary});writecsv(ROOT/'results/metrics.csv',metrics);writecsv(ROOT/'results/fold_metrics.csv',fold_metrics);writecsv(ROOT/'results/missed_targets.csv',misses);writecsv(ROOT/'results/unmatched_predictions.csv',fps)
 writecsv(ROOT/'results/per_image_metrics.csv',[{k:r[k] for k in ['arm','filename','id','fold','tp','fp','fn']} for r in scored])
 raw=next(r for r in metrics if r['arm']=='raw_qwen' and r['format_rule']=='strict' and r['iou_threshold']==0.5);sft=next(r for r in metrics if r['arm']=='sft_qwen' and r['format_rule']=='strict' and r['iou_threshold']==0.5)
 decision={'raw':raw,'sft':sft,'dedicated_reference':ref,'delta_f1_sft_minus_raw':sft['f1']-raw['f1'],'delta_f1_sft_minus_dedicated':sft['f1']-ref['f1'],'extra_true_positives_sft_minus_raw':sft['tp']-raw['tp'],'new_round_authorized':False,'paper_novelty_established':False,'scope':'one-seed historical internal date-heldout feasibility; not new-event generalization or a new method'}
 dump(ROOT/'results/decision.json',decision)
 # Exactly the two prior smoke-test images: preselected before this trial, no best-case selection.
 ids=read(ROOT/'data/two_registered_cases.json')['ids'];font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
 canvas=Image.new('RGB',(1760,1040),(22,22,22));d=ImageDraw.Draw(canvas)
 for ridx,ident in enumerate(ids):
  gt=byid[ident];original=Image.open(gt['path']).convert('RGB')
  for col,arm in enumerate(['provided_gt','raw_qwen','sft_qwen','dedicated448_seed26']):
   x=col*440;y=ridx*520;canvas.paste(original,(x,y+32));d.text((x+8,y+7),arm,font=font,fill='white')
   row=None if arm=='provided_gt' else next(r for r in scored if r['arm']==arm and r['id']==ident)
   boxes=gt['boxes'] if row is None else row['predictions_original_xyxy'];color={'provided_gt':'lime','raw_qwen':'orange','sft_qwen':'cyan','dedicated448_seed26':'magenta'}[arm]
   for j,b in enumerate(boxes):d.rectangle([x+b[0],y+32+b[1],x+b[2],y+32+b[3]],outline=color,width=2);d.text((x+b[0]+2,y+32+b[1]-15),str(j+1),font=small,fill=color)
   text=Path(gt['path']).name if row is None else 'TP '+str(row['tp'])+'  FP '+str(row['fp'])+'  FN '+str(row['fn'])+('  FORMAT ERROR' if row['format_errors'] else '')
   d.text((x+8,y+478),text,font=small,fill='white')
 canvas.save(ROOT/'results/two_registered_cases_comparison.png')
 heading='少样本定位后训练试验报告'
 lines=['# '+heading,'','本轮使用Qwen3-VL-4B-Instruct，NF4四位基座冻结，仅训练语言部分q/v投影LoRA。采用原3个日期fold，seed26，每fold固定60次更新，共180次、720次训练图前向。无真实图增强，无图级库扩展，无学生蒸馏。','', '## 真实留出结果','', '| 版本 | TP | 计分FP | FN | Precision | Recall | F1 | 格式异常图 |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for r in [raw,sft,ref]:lines.append('| '+r['arm']+' | '+str(r['tp'])+' | '+str(r['fp'])+' | '+str(r['fn'])+' | '+format(r['precision'],'.2%')+' | '+format(r['recall'],'.2%')+' | '+format(r['f1'],'.2%')+' | '+str(r['invalid_output_images'])+' |')
 lines+=['','主规则：原图坐标，严格IoU>0.5，一对一匹配；先池化39图TP/FP/FN再计算F1。格式错误保留，不重问模型。单四元组包装等格式修复另列，不混入主结果。旧专用模型为seed26的74.42%，不是三seed均值74.81%。','', 'SFT相对原始模型变化：'+format(decision['delta_f1_sft_minus_raw']*100,'+.2f')+'个百分点；相对旧专用模型：'+format(decision['delta_f1_sft_minus_dedicated']*100,'+.2f')+'个百分点。','', '## 这能证明什么','', '这些结果只回答本次固定LoRA后训练能否改善历史内部留出定位。两个预先登记的案例仅用于直观核对，判断以全部39图为准。各日期整组排除，每个SFT输出来自没用该日期训练的模型；全部三个final60锁定后才统一推理，没有挑权重、提示、阈值或种子。','', '39图45框已经被多次分析、用于研究设计，日期分组不能抹去历史开发偏差；日期也不等于严格独立物理事件。既有框完整性仍未由新专家复核，计分FP不能一概当作自然误检；没有新的真实负图部署评估。图级标签和未审48图均未当作空间真值或负样本。','', '## 论文前景','', '本轮实现的是标准监督微调/LoRA，单凭提升不能确立CVPR级方法创新。已有Qwen定位微调接口和Visual-RFT等视觉后训练研究。若获得明确实际增量，下一步研究资格仍取决于：相同标注预算下优于普通SFT/专用检测器、提出可区分的新机制、补新事件可靠空间评估和消融；本轮不会自动启动这些新工作。若微调仍弱于旧模型，应如实保留负结果，不扩大伪标签或蒸馏来掩盖教师错误。','', '参考：[Qwen官方微调](https://github.com/QwenLM/Qwen3-VL/blob/main/qwen-vl-finetune/README.md)；[Visual-RFT](https://arxiv.org/abs/2503.01785)。','', '## 预检与资源','', '首版预检完成3次人工图优化并通过恢复后下一步逐位一致，但首次前向引起80个冻结bias从float16精确转float32，触发初始字节签名防线。只读诊断证明第二次前向稳定；在正式冻结前加入严格允许的精确bias预热校验并重跑3次人工图检查，累计6次，真实预检更新0。原失败、源码和日志均保留，预检模型未作正式初始化。','']
 for a in train_audits:lines.append('- fold'+str(a['fold'])+'：训练'+str(a['train_images'])+'张，留出'+str(a['heldout_images'])+'张；峰值PyTorch预留显存'+format(a['peak_reserved_MiB'],'.0f')+' MiB；首5步平均loss '+format(a['first5_mean_loss'],'.4f')+'，末5步 '+format(a['last5_mean_loss'],'.4f')+'。训练loss不替代留出定位。')
 lines+=['','## 可复查文件','', 'results/metrics.csv、fold_metrics.csv、per_image_metrics.csv、missed_targets.csv、unmatched_predictions.csv保存全部数值与名单；raw_predictions.json和predictions/保留原始模型文本；scored_predictions.json保留每框匹配及IoU；各fold的final.pt保留完整LoRA键集及优化器/RNG；binding.json绑定源代码、数据清单、依赖和预检。','', '![两例对照](results/two_registered_cases_comparison.png)','', '本次为同一执行者的本地数值/文件复核，不冒称独立P2；也不标记整个研究项目完成。']
 (ROOT/'试验报告.md').write_text('\n'.join(lines),encoding='utf-8')
 audit={'state':'local_numeric_audit_pass','independent_reviewer':False,'bound_files_checked':len(binding['files']),'training_updates':180,'training_sample_forwards_checked':720,'generation_calls':78,'images':39,'gt':45,'fold_audits':train_audits,'all_final_adapter_cpu_reload_pass':True,'all_finals_used_in_heldout_inference':True,'same_preprocessing_pair_checks':39,'old_reference_counts_recomputed':[32,9,13],'metrics':metrics,'decision':decision,'visual_review_pending':True}
 dump(ROOT/'review/numeric_audit.json',audit)
 print(json.dumps({'event':'local_numeric_audit_pass','raw':raw,'sft':sft,'reference':ref},ensure_ascii=True),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:
  import traceback
  dump(ROOT/('review/audit_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc()});raise
