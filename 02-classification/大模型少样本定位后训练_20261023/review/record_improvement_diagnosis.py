from pathlib import Path
import json,sys,hashlib,collections,statistics
p=Path(sys.argv[1]);source=p/'results/scored_predictions.json';rows=json.loads(source.read_text(encoding='utf-8'))['records'];s=[r for r in rows if r['arm']=='sft_qwen'];multi=[r for r in s if len(r['gt_original_xyxy'])>1];single=[r for r in s if len(r['gt_original_xyxy'])==1]
def summary(rs):
 tp=sum(r['tp'] for r in rs);fp=sum(r['fp'] for r in rs);fn=sum(r['fn'] for r in rs)
 return {'images':len(rs),'targets':tp+fn,'predicted_boxes':tp+fp,'tp':tp,'fp':fp,'fn':fn,'recall':tp/(tp+fn),'f1':2*tp/(2*tp+fp+fn)}
miss=[]
for r in s:
 for j in r['fn_gt_indices']:miss.append(max([v[j] for v in r['iou_matrix']],default=0))
d={'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'single_target_images':summary(single),'multiple_target_images':summary(multi),'prediction_count_distribution':dict(collections.Counter(len(r['predictions_original_xyxy']) for r in s)),'missed_targets_by_best_iou':{'le_0.1':sum(v<=.1 for v in miss),'0.1_to_0.3':sum(.1<v<=.3 for v in miss),'0.3_to_0.5':sum(.3<v<=.5 for v in miss)},'hypotheses_not_proven_causes':['single-target-dominant training plus per-image answer loss may encourage premature end of box list','frozen visual encoder/merger may limit specialized spatial adaptation'],'recommended_first_followup':'One controlled training-data/weight-balancing change based only on each fold train GT counts; same model,prompt,rank,lr,60 updates/fold,3folds,IoU>0.5. No checkpoint/threshold selection. Exact sampling/weight rule must be frozen before any new result.','followup_training_started':False,'no_new_data_or_GT_edits':True}
f=p/'review/improvement_bottleneck_diagnosis.json';f.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
text='''# 本轮后训练的提升空间分析

39图中34张单目标、5张多目标。模型38张只报1框、1张报2框。单目标34个目标检出25个，F1=73.5294%；多目标5图11目标只检出2个，召回18.1818%，造成9个漏检，占全部18漏检的一半。多目标图中少报框和位置错误同时存在，不能把全部问题都归为数量。

18个漏检中，11个最大IoU<=0.1，4个在(0.1,0.3]，3个在(0.3,0.5]。因此明显错位/遗漏是主要问题，略微调整框大小只能覆盖少数病例。

优先建议单独验证多目标训练均衡：仅依据各fold训练标签的目标数调整采样或监督权重，保持原模型、提示、分辨率、LoRA、学习率与60步不变。精确规则需在新试验启动前冻结。本记录是分析与建议，未启动追加训练。这个变化是标准训练改进，不自动算论文创新。

若仍不足，再单独测试视觉到语言投影层的小型适配。当前只更新语言q/v LoRA，视觉部分冻结；是否为性能限制还需对照，不能凭经验断言。60步意味着每折240次训练图前向，每张平均约9次；训练loss继续下降不证明留出表现一定随步数增加。

所有分析使用历史反复开发的39图，不构成独立事件验证。原结果、标注、冻结训练源和复现清单保持不变。本次新增分析记录另存SHA。
'''
md=p/'review/提升空间分析_20261023.md';md.write_text(text,encoding='utf-8');binding={'files':[{'path':str(q.relative_to(p)),'sha256':hashlib.sha256(q.read_bytes()).hexdigest()} for q in [f,md]],'original_training_binding_sha256':hashlib.sha256((p/'binding.json').read_bytes()).hexdigest(),'no_training_or_inference':True};(p/'review/improvement_analysis_binding.json').write_text(json.dumps(binding,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(d,ensure_ascii=True))
