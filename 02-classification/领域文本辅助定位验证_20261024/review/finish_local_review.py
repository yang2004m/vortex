import json,sys,csv,hashlib,html,statistics
from pathlib import Path
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'code'))
from common import verify_binding

def read(p):return json.loads((R/p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,x):(R/p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
now=datetime.now(timezone.utc).isoformat()
assert read('review/numeric_audit.json')['state']=='PASS'
assert read('review/grouped_metric_audit.json')['state']=='PASS'
ex=list((R/'results').glob('launcher_exit_*.json'))
assert len(ex)==1 and json.loads(ex[0].read_text(encoding='utf-8-sig'))['exit_code']==0
for b in ('review/audit_source_binding.json','review/grouped_metric_source_binding.json'):
 for f in read(b)['files']:assert sha(R/f['path'])==f['sha256']
binding=verify_binding(full=False)
names={'A_basic':'基础指令','B_knowledge':'极光知识','C_unrelated_length_control':'等长度无关文字'}
g=read('results/grouped_metrics.json');s=read('results/summary.json');pc=read('review/visual_cases.json')['records']
observations={
'I019f477d2b690128ab7c':'实际查看四面板：确认框位于亮弧中部的小卷折。A框与该位置重叠，B框稍向上且更高，二者严格IoU>0.5；C输出空列表。可见小目标，页面叠框与原始数值一致。',
'I03213011218af88d6273':'实际查看四面板：用户确认框分别位于左下和右侧两处较弱结构。画面另有很亮的上部弧及斜向亮线。A/B/C均输出空列表，两个标注目标均未检出；按多框任一命中口径仍为未命中。',
'I07bf7733773fd5750948':'实际查看四面板：确认目标位于下部亮带的小卷折。A框贴近确认框，B框更宽且偏左，二者IoU均>0.5；C未输出框。上部的大亮弧未被A/B框选。',
'I5c984b3f2cc209382987':'实际查看四面板：该图人工确认无目标。A/B在较暗弧带的中左部输出相近小框，按当前人工标签各计FP1；C输出空列表。此处仅核对显示和计分，不替代极光专家重标。'}
visual=[]
for v in pc:
 assert sha(R/'data/images'/(v['id']+'.jpg'))==v['sha256']
 visual.append({**v,'observation':observations[v['id']],'prediction_sources':[{'arm':a,'path':'results/predictions/'+a+'/'+v['id']+'.json','sha256':sha(R/'results/predictions'/a/(v['id']+'.json'))} for a in names]})
put('review/visual_acceptance.json',{'state':'PASS','time':now,'method':'Actual browser screenshots of all four panels for all four preselected cases; narrower viewport inspected upper and lower rows separately','url':'http://127.0.0.1:7950/review/gallery.html','cases':visual,'cases_count':4,'prediction_panels_checked':12,'human_label_panels_checked':4,'image_color':'Original grayscale images; green human boxes and yellow predicted boxes visually distinguished','all46_visually_examined':False,'expert_reannotation':False,'same_author_local_review':True,'independent_reviewer':False})
loss=[]
for a in names:
 h=read('results/runs/'+a+'/training_history.json');assert len(h)==120
 blocks=[{'first_step':i+1,'last_step':i+20,'mean_loss':statistics.mean(z['loss'] for z in h[i:i+20])} for i in range(0,120,20)]
 loss.append({'arm':a,'actual_updates':120,'presentations':480,'training_images':275,'equivalent_training_passes':480/275,'training_step_seconds_sum':sum(x['seconds'] for x in h),'blocks':blocks,'first_loss':h[0]['loss'],'last_loss':h[-1]['loss']})
put('review/training_budget_diagnostic.json',{'time':now,'scope':'Post-run descriptive diagnosis of saved training history; no new optimizer updates or heldout generations','rows':loss,'inference':'120 updates is a short screen; train CE does not establish heldout F1 convergence. Knowledge arm last20 mean almost equals previous20; duration alone is unproven as explanation. All arms received same update budget.','no_additional_experiment_started':True})
lines=['# 训练时长诊断与本轮分组结果','','本轮每组120步，batch4，共480次图像呈现；训练275张，约1.75遍。实际优化步骤耗时约6.7–8.8分钟/组（不含载入、预检和评估）。这是短程可行性初筛，不能视为充分训练后性能上限。','','|组别|1–20步平均损失|81–100步|101–120步|','|---|---:|---:|---:|']
for x in loss:lines.append('|%s|%.4f|%.4f|%.4f|'%(names[x['arm']],x['blocks'][0]['mean_loss'],x['blocks'][4]['mean_loss'],x['blocks'][5]['mean_loss']))
lines+=['','知识组最后两段0.7063→0.7059，下降已经很小；基础组仍有小幅下降。不同批次样本难度也会影响区间平均值。记录没有证明训练已充分收敛，也没有证明增加时长必然提高定位F1。','损失是给定正确答案前文时的坐标文本交叉熵；最终指标来自自由生成框的IoU匹配。两者不能等同。视觉编码器及基础权重冻结，仅语言注意力q/v LoRA参与更新，训练再久也不会直接更新视觉编码器。','','## 固定评估结果','按用户要求按人工框数分组：单框36张、多框6张、无目标4张。严格IoU>0.5。','','|组别|单框F1|多框至少命中一个F1|命中图数|全部目标原始F1|','|---|---:|---:|---:|---:|']
for a in names:
 rr={x['metric']:x for x in g['all_metrics'] if x['arm']==a and x['iou']==.5};m=rr['multiple_target_any_hit_localization_F1']
 lines.append('|%s|%.2f%%|%.2f%%|%d/6|%.2f%%|'%(names[a],100*rr['single_target_box_F1']['f1'],100*m['f1'],m['tp'],100*s['primary'][a]['f1']))
lines+=['','多框F1为至少定位到一个目标的图级宽松指标：命中记TP1；未命中记FN1，有框却全错再记FP1；命中后额外框不扣分。命中率3/6=50%，其F1为60%，两者不同。原始逐框F1不被覆盖。','','知识组相对基础组少5个计分FP，但多4个FN；输出37框降到28框，表现更保守。该现象与知识文本提高了检出门槛一致，但不能据此证明模型内部机制。B-A原始F1差为-4.40个百分点，按21日期组配对bootstrap95%区间[-16.08,+5.35]个百分点；B-C为+6.34，区间[-1.96,+16.67]。本轮未证明稳定收益。','','## 后续验证建议（尚未执行）','应把训练预算作为唯一新变量，三组统一延长，预先固定训练步数、阶段检查点和停止规则。先从现有训练日期内划出开发日期，不依赖当前46张反复挑选最好权重；这46张已看过结果，应记录为开发用留出集，不能再称新盲测。最终另留未用于决策的新日期图用于确认。','比较开发集F1是否仍随训练增加、训练与开发表现是否分离，再决定是否预算不足。若训练损失下降而开发F1恶化，应处理过拟合、数据覆盖或目标定义；若三组都提高但B仍不优于A，不能把增加时长称为知识创新的证据。','延长步数之前不同时改变提示词、损失、视觉分支和采样策略；否则无法判断提高来自哪里。本轮原120步结果、原始回答和全部检查点保留。','','本轮360真实更新、138真实生成均已完成，数值与分组审计PASS，4张预选病例已实际浏览。审核为同作者本地核验，未声称独立专家评阅。原始39张约74%与本轮46张标签和日期不同，不能直接比较为模型退步或进步。']
(R/'review/训练时长与分组结果.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
# A separately signed result landing page leaves the originally bound gallery unchanged.
trs=[]
for a in names:
 rr={x['metric']:x for x in g['all_metrics'] if x['arm']==a and x['iou']==.5};m=rr['multiple_target_any_hit_localization_F1'];n=rr['negative_images']
 trs.append('<tr><th>'+names[a]+'</th><td>%.2f%%</td><td>%.2f%%</td><td>%d / 6</td><td>%.2f</td></tr>'%(rr['single_target_box_F1']['f1']*100,m['f1']*100,m['tp'],n['negative_FP_per_image']))
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>单框、多框分组结果</title><style>body{font:16px "Segoe UI","Microsoft YaHei",sans-serif;line-height:1.8;color:#18383d;background:#f2f6f6;margin:0}main{max-width:1100px;padding:28px;margin:auto}h1{font-size:27px}section{background:white;border:1px solid #d9e4e5;border-radius:12px;padding:22px;margin:18px 0}.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%}td,th{padding:12px;border-bottom:1px solid #dce5e6;text-align:right}th:first-child{text-align:left}a{color:#00746f}small{color:#657b7d}.button{display:inline-block;background:#176d66;color:white;text-decoration:none;border-radius:7px;padding:10px 17px}iframe{width:100%;height:1000px;border:1px solid #d7e0e2;border-radius:10px}</style><main><h1>单框与多框：分别评估</h1><p>46张日期留出图 · 36张单目标 / 6张多目标 / 4张无目标 · 严格IoU &gt; 0.5</p><section><div class="scroll"><table><tr><th>组别</th><th>单框F1</th><th>多框任一命中F1</th><th>多框命中图数</th><th>无目标FP/图</th></tr>'''+''.join(trs)+'''</table></div><p>多框中只要有一个预测框命中任意一个确认目标，该图即命中；其余框不扣分。没有命中记FN1，有预测但全部错误再记FP1。<strong>至少找到一个与找全所有目标，衡量的是不同能力。</strong></p><small>按人工框数分组；36、6、4张不混合平均。多框仅6张，命中率3/6=50%，其F1=60%。分组口径由用户在推理阶段补充提出，原始逐目标结果保留。</small></section><section><h2>这次是否训练太短？</h2><p>每组120步、约1.75遍训练集，属于短程初筛。知识组最后两段20步损失为0.7063和0.7059，已接近持平；训练损失仍不能替代定位F1的收敛判断。本轮不能排除训练预算不足，也不能把它认定为主要原因。</p><p>知识组相对基础组少5个计分误检、多4个漏检。本次尚未证明知识文本提高定位性能。所有原始输出与检查点完整保留。</p><p><a href="训练时长与分组结果.md">训练时长与结果报告</a> · <a href="分组评估报告.md">分组定义报告</a> · <a href="../results/grouped_metrics.csv">分组汇总CSV</a> · <a href="../results/grouped_per_image.csv">逐图分组CSV</a></p><a class="button" href="gallery.html">查看原图、人工框和三组预测</a></section><h2>原始全部目标计分与预测浏览</h2><p>下方原始页面顶部F1采用全部目标逐框计分，与上面的多框宽松指标不同。</p><iframe title="三组预测浏览" src="gallery.html"></iframe><p><small>同作者本地数值/文件核验通过；4张预选病例实际检查完成。单个种子、单次划分、模型辅助人工标签，属于内部验证。</small></p></main></html>'''
(R/'review/index.html').write_text(page,encoding='utf-8')
put('review/final_review_source_binding.json',{'time':now,'scope':'Review-only final visual attestation, training duration diagnosis and grouped result landing; original training and audit source bindings unchanged','files':[{'path':f,'sha256':sha(R/f)} for f in ('review/finish_local_review.py','review/index.html')]})
w=read('review/work_status.json');w.update(state='bounded_validation_complete_local_numeric_visual_review',completed_utc=now,root=str(R),remaining=[],results_url='http://127.0.0.1:7950/review/index.html',server_session=51454,real_updates=360,real_generations=138,grouped_evaluation_complete=True,visual_cases_actually_checked=4,independent_reviewer=False,additional_training_started=False)
put('review/work_status.json',w)
put('review/audit_status.json',{'state':'local_numeric_grouped_visual_review_complete','time':now,'core_numeric_audit':'review/numeric_audit.json','grouped_metric_audit':'review/grouped_metric_audit.json','visual':'review/visual_acceptance.json','same_author_local_audit':True})
put('review/end_to_end_completion.json',{'state':'COMPLETE_BOUNDED_VALIDATION','time':now,'binding_sha256':binding,'durable_launcher_exit_code':0,'numeric_audit':'PASS','grouped_audit':'PASS','visual_checks':'4 preselected cases x 4 panels actually viewed','formal_optimizer_updates':360,'artificial_preflight_optimizer_updates':3,'artificial_preflight_generations':1,'formal_generations':138,'optimizer_replays':0,'extra_generation_calls':0,'automatic_additional_trial':False,'worker_pipeline_status_left_as_original_computation_receipt':True,'limitations':['one seed / one split / internal model-assisted human labels','supplemental grouped scoring requested during inference','no independent expert reviewer']})
put('review/milestones.json',{'bounded_trial_results_recorded':now,'user_informed_numeric_grouped_result':True,'user_training_duration_question_evidence_saved':'review/training_budget_diagnostic.json','final_review_complete':now,'no_automatic_followup':True})
# Preserve previous manifest, then seal all completed artifacts, never mutable HTTP traffic.
old=R/'review/reproduction_manifest.json'
if old.exists():
 hist=R/'review/implementation_history/reproduction_manifest_before_final_review.json'
 assert not hist.exists();hist.write_bytes(old.read_bytes())
art=[]
for p in sorted(R.rglob('*')):
 if p.is_file() and p!=old and '__pycache__' not in p.parts:
  art.append({'path':p.relative_to(R).as_posix(),'sha256':sha(p),'bytes':p.stat().st_size})
put('review/reproduction_manifest.json',{'time':now,'binding_sha256':binding,'scope':'Completed standalone experiment root, excluding only this self-referential manifest and Python bytecode cache; server has no on-disk mutable traffic log','artifacts':art})
manifest=read('review/reproduction_manifest.json')
for x in manifest['artifacts']:assert sha(R/x['path'])==x['sha256']
print(json.dumps({'event':'bounded_validation_and_grouped_review_complete','manifest_files':len(art),'manifest_sha256':sha(old),'original_binding_sha256':binding,'real_updates':360,'real_generations':138,'visual_cases':4,'additional_training_started':False},ensure_ascii=True),flush=True)
