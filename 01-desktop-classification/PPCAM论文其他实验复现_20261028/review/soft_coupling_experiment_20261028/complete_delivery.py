import json,hashlib,shutil
from datetime import datetime,timezone,timedelta
from pathlib import Path
BASE=Path(__file__).resolve().parent;RUN=BASE/'run_03';ROOT=BASE.parents[1]
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def new(p,v):
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
assert read(RUN/'cpu_integrity_audit.json')['status']=='PASS'
summary=read(RUN/'summary.json');pred=read(RUN/'predictions_and_matches.json')
cases={r['source_id']:r for r in pred if r['checkpoint_role']=='final'}
notes={
 'L001':'C4将强响应移回原亮卷附近，但主框明显大于现有橙框；另有散碎预测。C1匹配1框，C4匹配0框，不能只看响应靠近就判断成功。',
 'L005':'C0整图无响应／无预测；C4保留PSA局部响应。C1有3框、C4有4框，均匹配1个现有框；新增散点不能因漏标直接判误检。',
 'L006':'C0／C1／C4均保留局部框簇；各匹配2个现有框，无新增匹配，不是所有图都改善。',
 'L028':'C0响应和多个预测分散；C4与C1均回到中央卷附近并匹配1个现有框；C1有1框，C4有2框。',
 'L019':'C0无预测，C1和C4均显示两个局部框；C4边界变化使第2个现有框达到IoU门限，是相对C1唯一新增匹配。',
 'L003':'C0框较小；C1和C4框扩大并分别匹配现有框，C4没有超过C1的匹配数。'}
visual=[]
for sid,note in notes.items():
 p=RUN/'final/gallery'/f'{sid}_comparison.jpg'
 visual.append({'source_id':sid,'viewed_image':str(p),'sha256':sha(p),'viewed_panels':['original_with_reference','C0','C1','C4'],'actual_technical_observation':note,'counts':{k:{'boxes':len(cases[sid]['variants'][k]['boxes_xyxy']),'reference_matches':cases[sid]['variants'][k]['matched_reference_boxes'],'max_IoU':cases[sid]['variants'][k]['max_pair_IoU']} for k in ['C0','C1','C4']}})
new(RUN/'technical_visual_acceptance.json',{'time':now(),'actual_panels_viewed':24,'cases':visual,'reviewer':'same assistant/local author; not independent P2','scope':'technical display/coordinate consistency; not expert whole-image semantic GT review','all39_semantics_reviewed':False,'best96_images_visually_reviewed':False,'legend':'orange existing incomplete reference; green all predictions; red independent minmax response','visual_integrity':'PASS','localization_accuracy_PASS_not_claimed':True})
report='''# 软耦合实验结果解读

已完成同一锁定PPCAM权重上的五组读出实验。结论：**组合方案缓解了原版的语义压制，但没有证明优于仅用PSA。**

本次固定α=0.5、T=1、原20×20网格、0.2出框阈值及原连通域规则。主结果为最终第100轮，原分类accuracy选择的第96轮仅作补充。两份权重各39张，共78次单图FP32前向、0次优化、0次反向、0次跳步、0次失败前向重放。旧模型、源图、标签及原产物未改动；没有恢复其他训练或automation。

## 主结果：最终第100轮

| 读出 | 预测框总数 | 匹配现有45框 | 空输出图 | 条件暂算F1* |
|---|---:|---:|---:|---:|
| C0 原PPCAM | 104 | 4 | 14 | 5.37% |
| C1 仅PSA | 119 | 12 | 0 | 14.63% |
| C2 仅残差软耦合 | 136 | 10 | 0 | 11.05% |
| C3 仅类别差分 | 180 | 8 | 0 | 7.11% |
| C4 类别差分＋PSA保底 | 142 | 12 | 0 | 12.83% |

\*用户已确认标注有漏标。此F1=2×现有标注匹配数/(全部预测框数+45)，只在“现有标注已完整”假设下成立；不是真实完整GT的F1，也不保证是真实F1下界。未匹配预测均为待判定，不能直接称误检；真实完整GT的precision／recall／F1未知。已标框召回C0为8.89%，C4为26.67%，范围仅为现有45框。

## 这次支持哪些机制判断

1. C4保留原C0的全部4个匹配，新增8个。原版14张全零图在C4中均有响应；这证实PSA保底消除了本批数据上的整图清零现象。它不保证出框边界或完整GT准确率。
2. C4与C1各匹配12框，但不是相同12框：C4新匹配L019的第2框，同时丢失L001的匹配。C4比C1多23个预测框；这些新增预测语义仍待核对，不能因漏标直接计为FP。
3. C2已从4个匹配恢复到10个；C3仅8个且预测更多；C4达到12个。说明保留PSA线索是当前有效部分；类别差分本身还没有提供净增益证据。不能以这些消融断言一般性的因果规律。
4. 第96轮补充结果方向相同：C0暂算5.23%、C1为15.66%、C4为12.63%；C4匹配12，C1匹配13。不能挑某轮或某图将C4包装成最佳。

## 实际查看的图

实际看了L001、L005、L006、L028，以及为解释得失补看的L019、L003，合计24面板。它们包含恢复、无增益和变差例。L005从原版空图恢复局部响应；L028中央响应恢复；L001虽回到亮卷附近，但框变大仍不匹配。逐图技术观察与文件SHA在technical_visual_acceptance.json。

完整图册gallery.html包含39张图×两份权重×五种读出，全部未筛选输出。每排原图橙框来自既有不完整标注，热图绿框为所有预测；每幅热图独立min-max，不能把不同图的颜色深浅当作绝对分数比较。此处仅实际检查6张显示，不声称全39张已完成专家语义复核。

## 下一步建议

当前不支持直接追加训练并宣称方案已成功。先把小规模正例与负例标齐，固定框应覆盖“局部卷心”还是“整个S结构”的规则；完整标注集按原帧／日期区分开发和测试。以PSA-only为强基线，同时观察召回与散框；若后续完整评价中C4仍不能超过PSA，优先保留PSA，而不是继续在这39图上调α、T、阈值找最好分数。

如研究训练端改进，应另立同预算对照，让融合图真正进入辅助分类／等变loss；这属于新训练实验，本次没有执行，也没有隐式启动。原方案提出的辅助loss尚未被本次读出结果验证。

## 复现与完整性

原版重导出的78张四图数组及logits与冻结保存值逐元素完全相等，预测框列表完全一致。原两份权重模型状态推理前后摘要相同；原633项绑定重新核对PASS。原始带符号S0/S1、D、G、8层PSA及C0—C4数组和逐图坐标均保留。CPU独立公式复算、最大匹配与稀疏匹配计数交叉核对PASS。

协议准备发生过一次BOM编码错误，随后一次权重字段误写epoch导致入口在前向前退出；实际字段为epoch_completed。run_01/run_02与当时源代码、错误绑定、durable退出及0前向记录均保留；修正版run_03另签协议。没有删除失败或重放已经执行的模型前向。

关键文件：protocol.json、inference_receipt.json、cpu_integrity_audit.json、summary.csv、predictions_and_matches.json、readout_diagnostics.json、attempt_history.json、technical_visual_acceptance.json、completion_receipt.json。本地同作者完整性核验不称独立P2；完整性PASS不等于准确性PASS。
'''
(RUN/'结果解读.md').write_text(report,encoding='utf-8')
new(RUN/'authorization_and_scope.json',{'time':now(),'latest_user_instruction':'很好，然后开始改进实验','earlier_instruction':'先暂停标准S型搜索，根据类别差分＋保留PSA线索的软耦合做实验','authorized_scope_executed':'same frozen checkpoints,5readout ablations,78image forwards,0updates','S_shape_search':'paused','TSCAM_CATR_and_old_automations':'remain paused','unexecuted_training_extension':'not started'})
new(RUN/'tool_process_completion.json',{'inference_tool_session':84451,'observed_process_exit_code':0,'analysis_tool_session':27750,'analysis_process_exit_code':0,'inference_durable_exit':read(RUN/'inference_exit.json'),'earlier_run02_tool_session':72352,'earlier_run02_exit_code':1,'earlier_run02_forwards':0})
# Add a current, narrow-scope authorization without modifying historical pause receipts.
tracking=RUN/'tracking_before_update';tracking.mkdir(exist_ok=False)
for name in ['work_status.json','milestones.json','后续检查说明.md']:shutil.copyfile(ROOT/'review'/name,tracking/name)
status=read(ROOT/'review/work_status.json');status.update({'state':'USER_AUTHORIZED_SOFT_COUPLING_INFERENCE_COMPLETE','soft_coupling_experiment':str(RUN.relative_to(ROOT)),'soft_coupling_new_forwards':78,'soft_coupling_new_updates':0,'soft_coupling_completion_time':now(),'soft_coupling_main_known_matches':{'original':4,'PSA':12,'proposed':12},'old_automations_remain_paused':True,'S_shape_search_paused':True,'automatic_resume':False})
(ROOT/'review/work_status.json').write_text(json.dumps(status,ensure_ascii=False,indent=2),encoding='utf-8')
milestones=read(ROOT/'review/milestones.json');milestones.update({'soft_coupling_inference_experiment_complete':True,'soft_coupling_experiment_result':str(RUN.relative_to(ROOT)),'soft_coupling_new_forward_count':78,'soft_coupling_new_optimizer_updates':0,'soft_coupling_report_time':now(),'S_shape_search_paused':True})
(ROOT/'review/milestones.json').write_text(json.dumps(milestones,ensure_ascii=False,indent=2),encoding='utf-8')
guide=ROOT/'review/后续检查说明.md';old=guide.read_text(encoding='utf-8-sig')
section='''## 最新：用户单独授权的软耦合读出实验已完成，其他任务仍暂停

用户在查看原版热图后明确要求“很好，然后开始改进实验”。只执行了固定final100／原accuracy选择best96的同权重C0—C4五组读出；α=.5、T=1、原出框规则不变，全39图，不使用S型筛选子集。总78次FP32前向、0优化、0反向、0AMP跳步／重放。原版78份四图与logits逐元素完全相同、原预测框全一致，旧633绑定重核PASS。报告review/soft_coupling_experiment_20261028/run_03/结果解读.md，图册同目录gallery.html。

final100原版匹配4/45、PSA12/45、组合C4为12/45；预测框104／119／142，空输出14／0／0。条件暂算F1为5.37%／14.63%／12.83%，已知漏标，不是真实完整GT的F1。C4相对C0新增8、丢失0；相对PSA新增L019第2框、丢失L001。缓解清零但未超过PSA，不能宣称已验证新模型优势。已实际看6例24面板，不称全39语义复核。

run_01 CPU编码错误，run_02元数据字段错误均在前向前；失败源/绑定/0计数/退出保留，run_03修正后另签。没有自动重放。S型搜索已按用户要求暂停；原automation、旧实验及TS-CAM/CATR保持暂停，无新增训练或调参自动授权。

'''
guide.write_text(old.split('\n',1)[0]+'\n\n'+section+old.split('\n',1)[1],encoding='utf-8')
new(RUN/'completion_receipt.json',{'completed_at':now(),'status':'TECHNICAL_DELIVERY_COMPLETE_NOT_ACCURACY_PASS','scope':'5 frozen-weight readout ablations,39images,final100 and accuracy-best96','new_model_forward_attempts':78,'new_model_forward_completions':78,'new_optimizer_updates':0,'failed_entry_forwards':0,'automatic_replays':0,'actual_visual_panels':24,'CPU_integrity_audit':'PASS','full_GT_F1':None,'old_experiments_remain_paused':True,'files':{str(p.relative_to(RUN)):sha(p) for p in sorted(RUN.rglob('*')) if p.is_file()},'scripts':{p.name:sha(p) for p in [BASE/'experiment.py',BASE/'audit_and_diagnose.py',Path(__file__)]}})
print(json.dumps({'completed':str(RUN),'receipt_sha256':sha(RUN/'completion_receipt.json'),'actual_panels':24},ensure_ascii=True))
