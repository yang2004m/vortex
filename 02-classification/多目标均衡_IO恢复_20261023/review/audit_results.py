from pathlib import Path
import os,sys,json,csv,hashlib,math,re,traceback,collections,time
ROOT=Path(__file__).resolve().parent.parent
import numpy as np,torch
from PIL import Image,ImageDraw,ImageFont

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def tensorsha(t):
 t=t.detach().cpu().contiguous();h=hashlib.sha256();h.update(str(t.dtype).encode());h.update(str(tuple(t.shape)).encode());h.update(t.view(torch.uint8).numpy().tobytes());return h.hexdigest()
def statesha(s):
 h=hashlib.sha256()
 for n in sorted(s):h.update(n.encode());h.update(tensorsha(s[n]).encode())
 return h.hexdigest()
def csvout(path,rows):
 if not rows:return
 with Path(path).open('w',encoding='utf-8-sig',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def parse(text,r,repair=False):
 s=text.strip();adjust=[]
 if repair and s.startswith('```'):s=re.sub(r'^```(?:json)?\s*|\s*```$','',s).strip();adjust.append('code_fence')
 try:b=json.loads(s)
 except Exception:return [],['invalid_json'],adjust
 num=lambda x:isinstance(x,(int,float)) and not isinstance(x,bool) and math.isfinite(x)
 if repair and isinstance(b,list) and len(b)==4 and all(num(x) for x in b):b=[b];adjust.append('single_box_wrap')
 if not isinstance(b,list):return [],['top_level'],adjust
 pred=[];errors=[]
 for j,v in enumerate(b):
  if not isinstance(v,list) or len(v)!=4 or not all(num(x) for x in v) or not (0<=v[0]<v[2]<=1000 and 0<=v[1]<v[3]<=1000):errors.append(j);continue
  pred.append([v[0]*r['width']/1000,v[1]*r['height']/1000,v[2]*r['width']/1000,v[3]*r['height']/1000])
 return pred,errors,adjust
def iou(a,b):
 area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]));u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area;return area/u if u>0 else 0
def match(pred,gt,thr=.5):
 mat=[[iou(a,b) for b in gt] for a in pred];pairs=sorted([(v,i,j) for i,row in enumerate(mat) for j,v in enumerate(row)],key=lambda t:(-t[0],t[1],t[2]));pi=set();gi=set();hits=[]
 for v,i,j in pairs:
  if v<=thr:break
  if i not in pi and j not in gi:pi.add(i);gi.add(j);hits.append({'prediction_index':i,'gt_index':j,'iou':v})
 return {'tp':len(hits),'fp':len(pred)-len(hits),'fn':len(gt)-len(hits),'matches':hits,'fp_prediction_indices':[i for i in range(len(pred)) if i not in pi],'fn_gt_indices':[j for j in range(len(gt)) if j not in gi],'iou_matrix':mat}
def pooled(rows):
 tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows);return {'images':len(rows),'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else 0,'recall':tp/(tp+fn) if tp+fn else None,'f1':2*tp/(2*tp+fp+fn) if tp+fn else None}

def main():
 p=read(ROOT/'protocol.json');binding=read(ROOT/'binding.json')
 for e in binding['files']:assert sha(ROOT/e['path'])==e['sha256'],e['path']
 legacy=read(ROOT/'data/legacy39.json')['records'];byid={r['id']:r for r in legacy};assert len(legacy)==39 and sum(len(r['boxes']) for r in legacy)==45
 for r in legacy:assert sha(r['path'])==r['sha256']
 prior=read(ROOT/'data/reference_models.json');assert sha(prior['source_scored_path'])==prior['source_scored_sha256'] and sha(prior['source_final_lock_path'])==prior['source_final_lock_sha256']
 oldroot=Path(prior['source_root']);oldlog=[json.loads(s) for s in (oldroot/'results/optimizer_journal.jsonl').read_text(encoding='utf-8').splitlines() if s];oldstarts={(r['fold'],r['step']):r for r in oldlog if r['event']=='started'}
 journal=[json.loads(s) for s in (ROOT/'results/optimizer_journal.jsonl').read_text(encoding='utf-8').splitlines() if s];starts=[r for r in journal if r['event']=='started'];done=[r for r in journal if r['event']=='completed'];assert len(starts)==len(done)==180
 cpucheck={r['id']:r for r in read(ROOT/'review/input_precheck.json')['records']};lock=read(ROOT/'results/finals.lock.json');assert lock['optimizer_updates']==180 and lock['generation_calls_before_lock']==0
 recovery=read(ROOT/'data/io_recovery_history.json');assert sha(recovery['failed_journal_path'])==recovery['failed_journal_sha256']
 failed=[json.loads(x) for x in Path(recovery['failed_journal_path']).read_text(encoding='utf-8').splitlines()];failed_done=[r for r in failed if r['event']=='completed'];assert len(failed_done)==10
 current={(r['fold'],r['step']):r for r in done};replay_error=0.0
 for r in failed_done:
  got=current[r['fold'],r['step']];assert r['ids']==got['ids'] and r['image_weights']==got['image_weights'];replay_error=max(replay_error,abs(r['loss']-got['loss']))
 assert replay_error<=1e-6 and len(done)+len(failed_done)==190
 dump(ROOT/'review/replay_execution_audit.json',{'prior_updates':10,'this_attempt_updates':180,'total_actual_updates':190,'logical_final_updates':180,'replayed_steps':10,'replay_loss_max_abs_difference':replay_error})
 train_audit=[]
 for fold in range(3):
  tr=read(ROOT/('data/train_fold_'+str(fold)+'.json'))['records'];te=read(ROOT/('data/eval_fold_'+str(fold)+'.json'))['records'];groups={r['group_id'] for r in te};assert all(r['group_id'] not in groups and r['fold']!=fold for r in tr)
  mean=sum(len(r['boxes']) for r in tr)/len(tr);assert mean==p['treatment']['expected_means'][str(fold)]
  cached={r['id']:r for r in read(ROOT/('results/fold_'+str(fold)+'/input_manifest.json'))['records']};assert set(cached)=={r['id'] for r in tr}
  for r in tr:
   c=cached[r['id']];assert c['input_sha256']==cpucheck[r['id']]['input_sha256'] and c['target']==cpucheck[r['id']]['target'];assert c['gt_count']==len(r['boxes']) and c['loss_weight']==len(r['boxes'])/mean
  assert abs(sum(c['loss_weight'] for c in cached.values())/len(cached)-1)<1e-12
  begin=sorted([r for r in starts if r['fold']==fold],key=lambda r:r['step']);complete=sorted([r for r in done if r['fold']==fold],key=lambda r:r['step']);assert len(begin)==len(complete)==60
  for step,(a,b) in enumerate(zip(begin,complete),1):
   old=oldstarts[fold,step];assert a['ids']==b['ids']==old['ids'] and a['input_sha256']==old['input_sha256'];assert a['step']==b['step']==step
   assert a['loss_weights']==b['image_weights']==[len(byid[z]['boxes'])/mean for z in a['ids']]
   assert a['groups']==old['groups'] and not(set(a['groups'])&groups)
   assert abs(sum(w*l for w,l in zip(b['image_weights'],b['image_losses']))/4-b['loss'])<1e-9
   assert abs(sum(b['image_losses'])/4-b['unweighted_loss'])<1e-9 and math.isfinite(b['grad_norm']) and b['nonzero_gradient_tensors']>0
  final=next(f for f in lock['finals'] if f['fold']==fold);assert sha(final['path'])==final['file_sha256'];c=torch.load(final['path'],map_location='cpu',weights_only=False)
  assert c['fold']==fold and c['step']==60 and c['initial_adapter_sha256']==p['reference_initial_adapter_sha256'] and c['frozen_state_sha256']==lock['frozen_state_sha256'];assert len(c['adapter'])==144 and statesha(c['adapter'])==final['adapter_state_sha256'] and all(torch.isfinite(v).all() for v in c['adapter'].values());del c
  state=read(ROOT/('results/eval_fold_'+str(fold)+'_state.json'));assert state['canonical_exact_frozen_value_sha256']==lock['frozen_state_sha256'] and state['raw_frozen_state_sha256']==state['expected_raw_infer_sha256']
  train_audit.append({'fold':fold,'train_images':len(tr),'heldout_images':len(te),'mean_train_gt_count':mean,'updates':60,'paired_sample_forwards_checked':240,'full_final_adapter_cpu_reload':True})
 assert read(ROOT/'results/training_exit.json')['exit_code']==read(ROOT/'results/evaluation_exit.json')['exit_code']==0
 ev=read(ROOT/'results/eval_status.json');assert ev['generation_calls_started']==ev['generation_calls_completed']==39 and ev['base_exact_values_unchanged']
 outputs=read(ROOT/'results/raw_predictions.json')['records'];assert len(outputs)==39 and {r['id'] for r in outputs}==set(byid)
 inputrefs={r['id']:r for r in read(ROOT/'data/reference_input_signatures.json')['records']};scored=[];secondary=[]
 for r in outputs:
  assert r==read(ROOT/('results/predictions/'+r['id']+'.json'));gt=byid[r['id']];assert r['fold']==gt['fold'] and r['image_sha256']==gt['sha256'] and r['input_sha256']==inputrefs[r['id']]['input_sha256'] and r['grid']==[[1,28,28]]
  assert r['final_file_sha256']==next(f['file_sha256'] for f in lock['finals'] if f['fold']==r['fold'])
  boxes,err,adj=parse(r['raw_output'],gt);scored.append({'id':gt['id'],'filename':Path(gt['path']).name,'arm':'weighted_sft60','fold':gt['fold'],'gt_original_xyxy':gt['boxes'],'predictions_original_xyxy':boxes,'format_errors':err,'wall_stop_hit':r['wall_stop_hit'],'token_cap_hit':r['token_cap_hit'],**match(boxes,gt['boxes'])})
  bx,er,ad=parse(r['raw_output'],gt,True);secondary.append({'arm':'weighted_sft60','id':gt['id'],'adjustments':ad,**match(bx,gt['boxes'])})
 for r in prior['records']:
  assert r['gt_original_xyxy']==byid[r['id']]['boxes'];assert r['fold']==byid[r['id']]['fold'];newmatch=match(r['predictions_original_xyxy'],r['gt_original_xyxy']);assert all(newmatch[k]==r[k] for k in ['tp','fp','fn']);scored.append(r)
 arms=['uniform_sft60_reused','weighted_sft60','dedicated448_seed26'];metrics=[];splits=[];foldmetrics=[];misses=[];fps=[]
 for arm in arms:
  rr=[r for r in scored if r['arm']==arm];assert len(rr)==39
  for thr in [.3,.5,.7]:metrics.append({'arm':arm,'iou_threshold':thr,**pooled([match(r['predictions_original_xyxy'],r['gt_original_xyxy'],thr) for r in rr])})
  for name,cond in [('single',lambda r:len(r['gt_original_xyxy'])==1),('multiple',lambda r:len(r['gt_original_xyxy'])>1)]:splits.append({'arm':arm,'subset':name,**pooled([r for r in rr if cond(r)])})
  for fold in range(3):foldmetrics.append({'arm':arm,'fold':fold,**pooled([r for r in rr if r['fold']==fold])})
  for r in rr:
   for j in r['fn_gt_indices']:misses.append({'arm':arm,'filename':r['filename'],'id':r['id'],'fold':r['fold'],'gt_index':j,'gt_xyxy':json.dumps(r['gt_original_xyxy'][j]),'best_iou':max([v[j] for v in r['iou_matrix']],default=0)})
   for j in r['fp_prediction_indices']:fps.append({'arm':arm,'filename':r['filename'],'id':r['id'],'fold':r['fold'],'prediction_index':j,'box':json.dumps(r['predictions_original_xyxy'][j]),'best_iou':max(r['iou_matrix'][j],default=0),'meaning':'unmatched provided-box diagnostic, not expert-confirmed natural false object'})
 u=next(r for r in metrics if r['arm']==arms[0] and r['iou_threshold']==.5);w=next(r for r in metrics if r['arm']==arms[1] and r['iou_threshold']==.5);d=next(r for r in metrics if r['arm']==arms[2] and r['iou_threshold']==.5)
 assert [u[k] for k in ['tp','fp','fn']]==[27,13,18] and [d[k] for k in ['tp','fp','fn']]==[32,9,13]
 csvout(ROOT/'results/metrics.csv',metrics);csvout(ROOT/'results/target_count_metrics.csv',splits);csvout(ROOT/'results/fold_metrics.csv',foldmetrics);csvout(ROOT/'results/missed_targets.csv',misses);csvout(ROOT/'results/unmatched_predictions.csv',fps)
 csvout(ROOT/'results/per_image_metrics.csv',[{k:r[k] for k in ['arm','filename','id','fold','tp','fp','fn']} for r in scored]);dump(ROOT/'results/scored_predictions.json',{'records':scored,'supplementary_format_only':secondary})
 decision={'uniform':u,'weighted':w,'dedicated':d,'delta_f1_weighted_minus_uniform':w['f1']-u['f1'],'delta_tp':w['tp']-u['tp'],'delta_fp':w['fp']-u['fp'],'delta_fn':w['fn']-u['fn'],'new_candidate_improves_all_primary_counts':w['f1']>u['f1'] and w['tp']>=u['tp'] and w['fp']<=u['fp'],'no_automatic_next_round':True,'paper_novelty_established':False};dump(ROOT/'results/decision.json',decision)
 # Preselected QA: all five historical multi-object images, plus the original single hard case.
 font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
 ids=read(ROOT/'data/visual_case_ids.json')['ids'];casepaths=[]
 for ident in ids:
  gt=byid[ident];im=Image.open(gt['path']).convert('RGB');canvas=Image.new('RGB',(1760,520),(22,22,22));dr=ImageDraw.Draw(canvas)
  for col,arm in enumerate(['provided_gt']+arms):
   x=col*440;canvas.paste(im,(x,32));dr.text((x+7,7),arm,font=font,fill='white')
   for b in gt['boxes']:dr.rectangle([x+b[0],32+b[1],x+b[2],32+b[3]],outline='lime',width=1)
   if arm=='provided_gt':dr.text((x+7,478),Path(gt['path']).name,font=small,fill='white');continue
   r=next(r for r in scored if r['arm']==arm and r['id']==ident);color={'uniform_sft60_reused':'orange','weighted_sft60':'cyan','dedicated448_seed26':'magenta'}[arm]
   for j,b in enumerate(r['predictions_original_xyxy']):dr.rectangle([x+b[0],32+b[1],x+b[2],32+b[3]],outline=color,width=2);dr.text((x+b[0]+2,32+b[1]-16),str(j+1),font=small,fill=color)
   dr.text((x+7,478),'TP '+str(r['tp'])+' FP '+str(r['fp'])+' FN '+str(r['fn'])+'; boxes '+str(len(r['predictions_original_xyxy'])),font=small,fill='white');dr.text((x+7,498),'Green = provided GT; '+color+' = model',font=small,fill='white')
  path=ROOT/('results/case_'+ident+'.png');canvas.save(path);casepaths.append(str(path))
 lines=['# 多目标均衡后训练对照报告','','本轮只改变训练损失的图片权重：w_i=该图GT框数/本fold训练图平均GT框数；每步四图仍取加权损失之和除4。采样顺序、图像输入、监督答案、初始化、模型、LoRA、提示、60步、学习率、最终权重与IoU规则均保持原对照。','','|版本|TP|计分FP|FN|Precision|Recall|F1|','|---|---:|---:|---:|---:|---:|---:|']
 for r in [u,w,d]:lines.append('|'+r['arm']+'|'+str(r['tp'])+'|'+str(r['fp'])+'|'+str(r['fn'])+'|'+format(r['precision'],'.2%')+'|'+format(r['recall'],'.2%')+'|'+format(r['f1'],'.2%')+'|')
 lines+=['','全部39图45框先池化TP/FP/FN，主规则strict IoU>0.5；补充IoU0.3/0.7不替代主规则。旧专用模型为seed26，74.42%，不混用三seed均值74.81%。','','## 单目标与多目标','','|版本|子集|TP|FP|FN|F1|','|---|---|---:|---:|---:|---:|']
 for r in splits:lines.append('|'+r['arm']+'|'+r['subset']+'|'+str(r['tp'])+'|'+str(r['fp'])+'|'+str(r['fn'])+'|'+format(r['f1'],'.2%')+'|')
 lines+=['','相对原SFT的F1变化：'+format(decision['delta_f1_weighted_minus_uniform']*100,'+.2f')+'个百分点；TP/FP/FN变化分别为'+str(decision['delta_tp'])+'/'+str(decision['delta_fp'])+'/'+str(decision['delta_fn'])+'。正负结果均保留，不追加参数、阈值、提示或种子搜索。','','## 数据、来源与限制','','原3日期fold，seed26，每fold25–27训练图、60步，共180次更新和720次训练样本前向。每张图只由未训练其整日期组的模型预测；全部3final锁定后才统一39次生成。原始图像与框不改，原63.53%和旧448对照只读复用，不重训或重问。','','历史39图已反复用于分析和设计，本轮仍是内部开发；日期分组不等于独立物理事件，不能当新盲测。没有新专家空间标注和真实负图部署验证，计分FP不等于专家确认自然误检。视觉编码器/投影层仍冻结，只有语言q/v LoRA更新。普通损失加权不是新的论文贡献。','','## 验收与文件','','GPU预检只做3次人工图更新，预检模型不作初始化；微批加权梯度、磁盘恢复后下一步、训练/推理精度变化已核验。80个已知偏置只允许精确float16/float32转换，其余冻结状态及所有数值保持完整SHA不变。推理每fold末端在断言前保存原始与数值签名。','','全部180步与原SFT的720图片输入/顺序逐项配对核对，权重只来自训练fold；所有3final的144个LoRA张量CPU严格重载、有限值与SHA通过，39个新输出独立解码。此为同作者本地审计，不是独立P2或整个研究项目完成。','','metrics.csv、target_count_metrics.csv、fold_metrics.csv、per_image_metrics.csv、missed_targets.csv、unmatched_predictions.csv与scored_predictions.json保留全部数值；raw_predictions.json保留原始文本。六个预登记病例只用于必要视觉QA，未按好坏挑选。']
 (ROOT/'试验报告.md').write_text('\n'.join(lines),encoding='utf-8')
 audit={'state':'local_numeric_audit_pass','bound_files':len(binding['files']),'formal_updates':180,'paired_sample_forwards':720,'weighted_losses_recomputed':180,'new_generations':39,'old_controls_reused':78,'train_audit':train_audit,'metrics':metrics,'subset_metrics':splits,'decision':decision,'invalid_images':sum(bool(r['format_errors']) for r in scored if r['arm']=='weighted_sft60'),'generation_caps':sum(r['token_cap_hit'] for r in outputs),'generation_wallstops':sum(r['wall_stop_hit'] for r in outputs),'visual_paths':casepaths,'visual_review_pending':True,'independent_reviewer':False};dump(ROOT/'review/numeric_audit.json',audit);print(json.dumps({'event':'numeric_audit_pass','decision':decision,'subsets':splits},ensure_ascii=True),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:dump(ROOT/('review/audit_failure_'+str(int(time.time()))+'.json'),{'error':repr(e),'traceback':traceback.format_exc()});raise
