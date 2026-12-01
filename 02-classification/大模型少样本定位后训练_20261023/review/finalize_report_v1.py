from pathlib import Path
import json,sys,hashlib,csv,math,shutil,datetime
from PIL import Image,ImageDraw,ImageFont
p=Path(sys.argv[1]);sys.path.insert(0,str(p/'review'))
import audit_results as a
byid={r['id']:r for r in json.loads((p/'data/legacy39.json').read_text(encoding='utf-8'))['records']};sc=json.loads((p/'results/scored_predictions.json').read_text(encoding='utf-8'))['records'];raw=json.loads((p/'review/recovered_raw_predictions.json').read_text(encoding='utf-8'))['records']
sets={arm:{(r['id'],m['gt_index']) for r in sc if r['arm']==arm for m in r['matches']} for arm in ['sft_qwen','dedicated448_seed26']};s=sets['sft_qwen'];old=sets['dedicated448_seed26'];both=s&old;s_only=s-old;old_only=old-s
complement=[]
for category,items in [('both',both),('sft_only',s_only),('old_only',old_only)]:
 for ident,j in sorted(items):complement.append({'category':category,'id':ident,'filename':Path(byid[ident]['path']).name,'gt_index':j,'fold':byid[ident]['fold']})
with (p/'results/target_complementarity.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(complement[0]));w.writeheader();w.writerows(complement)
comp={'both':len(both),'sft_only':len(s_only),'old_only':len(old_only),'missed_by_both':45-len(s|old),'oracle_gt_union_is_not_an_actual_ensemble':True}
(p/'results/complementarity.json').write_text(json.dumps(comp,indent=2),encoding='utf-8')
ids=json.loads((p/'data/two_registered_cases.json').read_text(encoding='utf-8'))['ids'];font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16);small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)
canvas=Image.new('RGB',(1760,1040),(22,22,22));d=ImageDraw.Draw(canvas);cases=[]
for row,ident in enumerate(ids):
 gt=byid[ident];im=Image.open(gt['path']).convert('RGB')
 for col,arm in enumerate(['provided_gt','raw_qwen','sft_qwen','dedicated448_seed26']):
  x=col*440;y=row*520;canvas.paste(im,(x,y+32));d.text((x+8,y+7),arm,font=font,fill='white')
  for j,b in enumerate(gt['boxes']):d.rectangle([x+b[0],y+32+b[1],x+b[2],y+32+b[3]],outline='lime',width=1)
  if arm=='provided_gt':d.text((x+8,y+478),Path(gt['path']).name,font=small,fill='white');d.text((x+8,y+496),'Green = existing provided boxes',font=small,fill='lime');continue
  r=next(r for r in sc if r['arm']==arm and r['id']==ident);boxes=r['predictions_original_xyxy'];display=''
  if arm=='raw_qwen':
   rr=next(r for r in raw if r['arm']==arm and r['id']==ident);boxes,err,adjust=a.parse(rr['raw_output'],gt,True)
   if adjust:display='Display-only format normalization; original text retained'
  color={'raw_qwen':'orange','sft_qwen':'cyan','dedicated448_seed26':'magenta'}[arm]
  for j,b in enumerate(boxes):d.rectangle([x+b[0],y+32+b[1],x+b[2],y+32+b[3]],outline=color,width=2);d.text((x+b[0]+2,y+32+b[1]-15),str(j+1),font=small,fill=color)
  best=max([a.iou(pr,g) for pr in boxes for g in gt['boxes']],default=0);text='Strict TP '+str(r['tp'])+'  FP '+str(r['fp'])+'  FN '+str(r['fn'])+'; best IoU '+format(best,'.3f')
  d.text((x+8,y+478),text,font=small,fill='white');d.text((x+8,y+496),display or 'Green GT overlay; '+color+' model output',font=small,fill='white')
  cases.append({'id':ident,'filename':Path(gt['path']).name,'arm':arm,'tp':r['tp'],'fp':r['fp'],'fn':r['fn'],'best_iou_display':best,'display_only_format_normalization':bool(display)})
canvas.save(p/'results/two_registered_cases_comparison_v2.png')
(p/'results/two_registered_case_metrics.json').write_text(json.dumps(cases,indent=2),encoding='utf-8')
report=p/'试验报告.md';shutil.copyfile(report,p/'review/report_original_numeric_audit.md');text=report.read_text(encoding='utf-8');text=text.replace('![两例对照](results/two_registered_cases_comparison.png)','![两例对照]('+str(p/'results/two_registered_cases_comparison_v2.png').replace('\\','/')+')')
lead='''
## 结论与公平解释

标准LoRA后训练确有明显效果，但尚未超过旧专用检测器。严格格式下原始Qwen的F1=0，主要因为38图输出单四元组不符合框列表格式；不能只用这个0展示提升。对所有输出统一做不改坐标的格式规范化后，原始模型TP1/FP37/FN44，F1=2.4096%；微调模型TP27/FP13/FN18，F1=63.5294%，原生格式全部正确。因此提升涉及真实定位，并非仅格式修复。

旧448 seed26仍更好：TP32/FP9/FN13，F1=74.4186%。在IoU>0.7时，微调模型F1=28.2353%，旧模型=48.8372%，精确匹配仍有明显差距。IoU>0.3的70.5882%是补充宽松指标，不能替代本轮固定IoU>0.5目标。

两个最初失败的病例仍未通过严格匹配：N20091126G065140的框已缩到右侧局部附近，但IoU仍不足0.5；N20080111G052920仍漏掉两个原目标，并给出一个未匹配框。没有挑好看的案例替换它们。

## 互补性与下一步研究价值

微调Qwen和旧模型共同检出21个目标；Qwen另检出旧模型漏掉的6个，旧模型另检出Qwen漏掉的11个；两者共同漏7个。逐目标清单见target_complementarity.csv。这是值得进一步验证的互补证据，尚未实现可靠的融合或蒸馏，也没有把人工挑选两者正确框的覆盖率当作模型F1。

本次仅更新语言模型的q/v LoRA，视觉编码器没有被训练更新。此前提取的“语言融合前视觉层”不会因为这次SFT就获得新的学习更新。若后续蒸馏声称传递了新学到的定位知识，必须先核对知识所在的更新层，并与输出监督、普通特征蒸馏比较。

论文判断：这足以支持继续提出和检验研究问题，但标准SFT本身仍不是CVPR级贡献。当前没有新机制优于普通SFT的证据，没有新事件空间验证。后续应检验6个互补目标的可靠性、跨模态更新如何帮助定位，以及能否在相同真框预算下使专用模型获得额外增益；本轮不自动启动这些训练。

## 原流程失败与单独恢复的披露

原training阶段exit0，实际180次更新全部完成。原evaluation阶段的78次生成全部保存后，在末尾冻结字节签名校验处exit1；driver亦保留exit1，没有改写成原流程正常完成。原因是量化库在不使用autocast的推理模式将80个偏置从float32转回float16，而训练模式会反向精确提升。

单独受签的只读诊断用三个原final重建，验证所有80个偏置的数值完全保持、其他冻结状态不变、重新进入训练模式后完整冻结SHA精确恢复。该诊断0次优化器更新、0次generate；恢复审计只使用原78份文本，没有重训、重问、换权重或改冻结源码。

原退出时未保存终端全状态，因此不能声称已对原终端快照逐位比较；恢复结论来自冻结源码、只读推理路径和可复现的精确模式转换诊断。这项限制连同原错误、原receipt、恢复源代码和SHA全部保留。本轮结果是同作者本地恢复数值核验，不是独立P2。
'''
text=text.replace('## 真实留出结果',lead+'\n## 真实留出结果',1);report.write_text(text,encoding='utf-8')
proof={'state':'all_original_outputs_numerically_audited_after_separate_dtype_recovery','original_training_exit_code':0,'original_evaluation_exit_code':1,'original_driver_exit_code':1,'recovery_diagnostic':'review/mode_transition_diagnostic.json','recovery_auditor':'review/audit_results_recovery_v1.py','original_sources_unchanged':True,'optimizer_updates_formal':180,'optimizer_updates_preflight_all_attempts':6,'generate_calls':78,'new_generation_for_recovery':0,'new_optimizer_updates_for_recovery':0,'complementarity':comp,'visual_review_v2_pending':True}
(p/'review/evaluation_recovery.json').write_text(json.dumps(proof,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'complementarity':comp,'case_metrics':cases,'report':str(report)},ensure_ascii=True))
