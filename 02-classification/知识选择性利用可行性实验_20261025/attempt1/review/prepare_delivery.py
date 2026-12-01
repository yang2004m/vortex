"""Package completed results and explicitly authored browser observations; no training."""
import collections
import csv
import datetime
import hashlib
import json
import pathlib
import shutil
import statistics

ROOT = pathlib.Path(__file__).resolve().parents[1]
R = ROOT/'review'
EXPECTED='d97ad16e689f00a4c6b92448c37eb0e26b8893cd5be0c873a27f4eee1aabc8ab'


def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(p):
    h=hashlib.sha256()
    with pathlib.Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()


def read(name):return json.loads((ROOT/name).read_text(encoding='utf-8-sig'))


def dump(name,obj):
    with (R/name).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)


def text(name,s):
    with (R/name).open('x',encoding='utf-8') as f:f.write(s)


def main():
    assert sha(ROOT/'binding.json')==EXPECTED
    for name in ['numeric_audit','baseline_numeric_audit','cached_diagnostics']:
        assert read('review/'+name+'.json')['state']=='PASS'
    numeric=read('review/numeric_audit.json');diag=read('review/cached_diagnostics.json')
    labels={x['id']:x for x in read('data/development_labels.json')['records']}
    baselines=read('review/selected_baselines.json')
    # These observations were authored after actual browser screenshots, not inferred by this script.
    observations=[
      dict(id='I5c984b3f2cc209382987',group='negative',
           observation='暗背景中可见横贯图像的较弱弯曲光带。人工无框；M0/M1/M2相关知识条件均无金色框；50和275张原始检测器也无框。此次抽查负图无误检，不代表其余3张负图均正确。'),
      dict(id='I03213011218af88d6273',group='multi',
           observation='人工两个绿框位于图像左下部光带及右侧中部结构。M0/M1/M2均未出框，漏掉两个目标；275张原始检测器也未出框。50张检测器在上方亮团处出1框，未覆盖任何人工框，因此FP1/FN2。白色斜线与亮点仍在原图中，未修改图像。'),
      dict(id='I019f477d2b690128ab7c',group='single',
           observation='人工绿框位于斜向明亮光带下半部的局部弯折。三组金色框位置相同，与人工框有明显重叠，TP1；50张原始框略大并上移，但严格IoU仍大于0.5；275张原始框与三组最终框位置一致。'),
      dict(id='I07bf7733773fd5750948',group='single',
           observation='人工绿框位于下方较细光带的弯折，三组和275张原始框均覆盖该局部，TP1。50张检测器却框在上方强亮团，位置与人工框分离，FP1/FN1。已展开原坐标核对人工[191.84,298.76,228.36,329.12]、50张预测[287.14,90.46,342.00,140.92]及275张预测[185.42,297.41,217.03,334.52]。')]
    pilot_source=pathlib.Path('D:/classification/领域文本三组2400步对照_20261025/review/pilot_visual_cases.json')
    pilot=json.loads(pilot_source.read_text(encoding='utf-8-sig'))
    assert set(x['id'] for x in pilot['records'])==set(x['id'] for x in observations)
    with (R/'pilot_visual_cases.json').open('x',encoding='utf-8') as f:json.dump(dict(reused_preselection_source=str(pilot_source),source_sha256=sha(pilot_source),**pilot),f,ensure_ascii=False,indent=2)
    for x in observations:
        rec=labels[x['id']];assert sha(rec['path'])==rec['sha256']
        x.update(filename=rec['filename'],image_sha256=rec['sha256'],ground_truth_boxes=rec['boxes'])
        x['raw_detector_predictions']={regime:next(y for y in baselines[regime]['records'] if y['id']==x['id']) for regime in ['few','full']}
        x['head_predictions']={m:next(y for y in read(f'results/head_predictions/full_{m}.json')['conditions']['related']['records'] if y['id']==x['id']) for m in ['M0_visual','M1_fusion','M2_selective']}
    visual_sources=['data/development_labels.json','review/index.html','review/final_view_server.py','review/selected_baselines.json']
    visual_sources += [f'results/head_predictions/full_{m}.json' for m in ['M0_visual','M1_fusion','M2_selective']]
    visual_sources += ['results/detector_predictions/few_epoch24.json','results/detector_predictions/full_epoch12.json']
    dump('visual_acceptance.json',dict(state='PASS',time=now(),url='http://127.0.0.1:7956/',
        method='Actual cua_repl browser screenshots visually read by the assistant, with DOM controls and original coordinates checked.',
        unique_cases=4,head_conditions_reviewed=['related'],head_panel_occurrences=16,
        additional_raw_detector_panel_occurrences=12,total_panel_occurrences=28,
        distinct_case_overlay_combinations=24,all_46_images_visually_read=False,
        few_knowledge_heads_exist=False,filter_counts=dict(single=36,multi=6,negative=4),
        screenshots='Actual screenshots are retained as image tool responses in this conversation; no local screenshot file or screenshot SHA is claimed.',
        scope='Display and selected-case consistency acceptance, not acceptance of model efficacy or new labels.',
        sources={p:sha(ROOT/p) for p in visual_sources},observations=observations,
        same_author_local_audit=True,independent_reviewer=False))
    decision=read('results/engineering_decision.json');assert not decision['qualifying']
    curves=list(csv.DictReader((R/'detector_learning_curve.csv').open(encoding='utf-8-sig')))
    summary=list(csv.DictReader((R/'combined_comparison.csv').open(encoding='utf-8-sig')))
    start=read('review/run_start.json')['unix'];exit_=read('review/worker_exit.json')['unix']
    protocol=read('protocol.json');anchor=protocol['budget']['wall_anchor_unix']
    size=sum(p.stat().st_size for p in ROOT.parent.rglob('*') if p.is_file());free=shutil.disk_usage(ROOT).free
    assert size<4*2**30 and free>=20*2**30
    report=['# 知识选择性利用：首轮可行性实证分析','',
      '本轮训练、主数值核验、补充视觉基线核验及四例真实浏览器读图均已完成。预定联合门槛未通过，停止自动追加训练。这个结果没有证明模型获得了知识选择性利用能力。','',
      '## 核心结果','',
      '|训练量/方法|文本|全目标F1|TP / FP / FN|单框F1|多框任意命中F1|多框命中图数|负图FP/图|',
      '|---|---|---:|---|---:|---:|---:|---:|']
    for x in summary:
        if x['method']!='raw_detector' and x['condition']!='related':continue
        label=('50张' if x['regime']=='few' else '275张')+' '+x['method']
        report.append(f"|{label}|{x['condition']}|{float(x['all_F1']):.2%}|{x['TP']} / {x['FP']} / {x['FN']}|{float(x['single_F1']):.2%}|{float(x['multi_any_F1']):.2%}|{x['multi_hit_images']}/6|{float(x['negative_FP_per_image']):.2f}|")
    report += ['',
      'M2相关知识F1与纯视觉M0相同；相比M1仅高0.53个百分点，未达到相对两种基线均提高3个百分点的预定条件。M1的无文本→错误亮度文本只下降0.53个百分点，低于预定1个百分点的可测误导下限；不能据M2保持稳定就宣称“错误知识危害减半”。','',
      '275张原始检测器→M0重评分，TP从24到27，但FP从17到25；负图误检从2/4到3/4。全目标F1仅从53.93%到54.00%。多框命中图从2/6到3/6，单框F1反而下降。这些变化已由纯视觉分支实现，不能归因于知识。','',
      '## 50张分支为何没有知识对照结果','',
      '50张固定训练子集含54个人工框，没有整图负例；它按日期组SHA前缀固定选取，没有因看到类别统计而重抽。其候选框在46开发图上覆盖30/48目标，召回62.50%，低于75%前置门槛，因此M0/M1/M2三个知识比较分支均未训练。不能将空缺写成三种知识模型的零分，也不能据此作50/275张知识收益比较。其原始视觉基线已完整保留并核验。','',
      '275张组候选覆盖37/48目标（77.08%），满足前置门槛，但仍有11个目标没有IoU>0.5的候选。后续头只重评分、不回归新坐标，无法救回这些候选遗漏。训练RoI可加人工框和抖动；开发候选不加人工框，缓存标记、候选数量及冻结代码均已核查。','',
      '## 文本条件完整对照','',
      '|条件|M0全目标F1|M1全目标F1|M2全目标F1|','|---|---:|---:|---:|']
    for condition in ['none','related','unrelated','wrong_brightness','paraphrase','wrong_count_heldout']:
        vals=[next(x for x in summary if x['method']==method and x['condition']==condition)['all_F1'] for method in ['M0_visual','M1_fusion','M2_selective']]
        report.append('|'+condition+'|'+'|'.join(f'{float(v):.2%}' for v in vals)+'|')
    report += ['',
      'none为无文本；related为7条英文极光形态背景与研究者操作性判断规则；unrelated为图书目录无关文本；wrong_brightness将“亮度本身不充分”改为“最亮局部本身充分”；paraphrase为未训练同义改写；wrong_count_heldout为未训练的数量错误。相关背景的文献来源及操作性规则区别保存在data/text_conditions.json。错误句是合成干预，不作为科学知识。没有逐图知识适用标签，也没有新物理真值。','',
      '## 实证解释：稳定并不等于选择性利用','',
      '保存的结果显示，M2在所有6个条件下的最终框列表都与无文本时完全相同，相关知识并未带来正收益。M1的5种非空文本也给出相同框列表，只有与无文本相比的3张图发生变化。分数可有变化，故“框相同”不等于神经网络内部完全不依赖文本。','',
      'CPU读取已保存的CLIP文本向量得到：正确/错误亮度余弦相似度0.99935381，正确/错误数量0.99975750，正确/同义改写0.98823759，正确/无关文本0.91967929。7句平均会稀释单句干预；这些数值提示该文本表征对本次关键正误差异区分不足，但没有单独证明是哪一组件造成性能停滞。未重新编码、重训或挑选新提示。','',
      'M2逐图RoI门控均值再平均：相关知识0.01739484，错误亮度0.01738620。两者同样被压低。结合无正知识收益和相同最终框，较合理的解释是该实现偏向抑制文本影响，而没有展示“按图像证据区分正确知识与错误知识”。门控值不是知识正确率或置信校准指标，当前无逐图适用标签可验证它。该解释属于事后诊断，不替代预定门槛。','',
      '## 损失与训练预算','',
      '|训练量|epoch|训练当轮均值|保存的开发损失均值|全目标F1|','|---|---:|---:|---:|']
    for x in curves:
        report.append(f"|{x['regime']}|{x['epoch']}|{float(x['training_epoch_mean_loss']):.4f}|{float(x['development_loss_stored']):.4f}|{float(x['all_F1']):.2%}|")
    report += ['',
      '两档检测器均完成24epoch；每4epoch一次开发评估，共6次，按预先声明的最高全目标F1、同分取早规则选停。50张选择epoch24；275张选择epoch12（828步），并非训练最后epoch24（1656步）。275张epoch12后的训练损失继续下降，开发损失上升，F1从53.93%回落到epoch24的50.57%，不支持继续加长本实现训练就会改善。已使用开发集选停，不能称固定终点盲测。','',
      '三个重评分头均固定400更新，无中间挑选。前50/末50更新平均训练目标：M0 0.1150→0.0312，M1 0.1175→0.0274，M2 0.1165→0.0324。M2目标另含一致性与边际项，三组损失数值不可直接排名；下降仅表明训练目标被拟合，没有证明知识理解。','',
      '开发损失仅保留46图均值，没有逐图损失、各损失项或原始logits；补充核验对照了保存值与追加日志，没有独立重算开发损失。训练epoch均值已从原始更新日志重新汇总。检测器开发损失使用无梯度、固定RNG的训练模式检测损失路径，包含RPN/检测器损失，不应与分类头BCE或旧Qwen回答CE直接比较。','',
      '## 实际读图验收','',
      '浏览器实际打开7956，检查沿用的4个预选病例：人工+M0/M1/M2相关知识16面板，另检查人工+两档原始检测器12面板，共28次面板展示（24个不同病例/叠框组合）。仅4张不同图，没有冒称全部46张已读；没有修改原图或人工标注。截图为本对话工具实际回传，未虚构本地截图文件。单框36/多框6/负图4筛选、表格和展开的原坐标已核对。','']
    for x in observations:report += [f"- {x['filename']}：{x['observation']}"]
    report += ['',
      '## 核验、真实计数与适用边界','',
      f"- 本轮唯一完成更新{numeric['unique_updates']} = 检测器1968 + 275张组三个头各400。所有尝试实际完成{numeric['all_attempt_actual_completed_updates']}，其中失败原尝试64次完成在当前尝试中重放，单列64。原尝试65批开始、第65为已证AMP跳步未更新；原模型52步快照不含optimizer，因此当前从相同COCO初始状态重启，不声称完整状态续训或重放权重逐位一致。",
      '- 当前AMP跳步6次，原尝试另1次，均未形成优化器更新；重试不推进唯一step或scheduler。累计合成预检成功优化3次，额外溢出fixture 1次但优化0；真实预检0，语言模型生成0。',
      '- 原始视觉预测552条图像级记录（两档×6个检查点×46），三个头6条件828条，保留空结果及全部原坐标。补充逐图交付为选定原始基线92条+头828条，共920条。原始预测与冻结来源不被覆盖。',
      '- 主审计PASS；补充NumPy审计PASS，覆盖所有组别严格IoU>0.5、一对一逐框匹配、单框、多框任意命中、负图FP、最早最高开发选择、候选召回、321源图SHA和日期隔离。多框任意命中成功后不处罚额外框，与逐框F1分别报告，不平均。',
      f'- 当前尝试GPU工作耗时{(exit_-start)/60:.2f}分钟；包含失败尝试的训练wall锚点至完成{(exit_-anchor)/60:.2f}分钟（准备、下载及后续人工读图时间另计）。打包前整个实验根产物{size/2**30:.3f}GiB，D盘剩余{free/2**30:.2f}GiB，满足4GiB/20GiB限额。',
      '- 数值与读图均为同作者本地核验，不是独立P2。数据仍是275训练/46已使用开发（36单框、6多框、4负图），单种子工程筛查；现阶段不存在新的独立盲测、逐图知识真值或物理涡量真值。原人工框含human_selected_model来源，存在辅助标注锚定可能。',
      '- 本轮为COCO预训练检测器+冻结CLIP特征/文本+轻量重评分头，不能把它等同于旧Qwen知识提示实验。旧1200/2400、取消4800及7955以前结果保留只读，未恢复旧训练，也不将不同架构、阈值和开发选停结果作公平因果排名。',
      '- 原训练程序、协议、5070项绑定及code/audit.py保持原样；补充审计、解释和只读结果页位于review并另签。ROI backward等确定性警告保留，不承诺完全逐位复现。','',
      '## 资源决策与交付','',
      '预定继续投入联合条件未通过，停止自动训练，不启动多种子/消融、其他提示、阈值或seed搜索。若后续由人类安排新实验，应先针对候选遗漏、句子平均后的正误区分和门控普遍压低三个已观察到的问题提出可检验改动，再冻结新的有限协议；本轮不自动执行这些改动。独立评价仍需新增人工确认的数据。','',
      '结果页：http://127.0.0.1:7956/ 。review/combined_comparison.csv含全部20行基线与文本对照；detector_learning_curve.csv含12阶段学习/损失曲线；text_sensitivity.csv与condition_diagnostics.csv、text_embedding_cosines.csv为保存输出的事后诊断；per_image_predictions.csv、missed_images.csv、scored_false_positive_images.csv及original_coordinates.csv保留逐图与原坐标。冻结输入和可复核SHA见复现清单与artifact_manifest.json。']
    text('实证分析.md','\n'.join(report)+'\n')
    text('复现清单.md',f'''# 复现与只读核验清单

实验根：`{ROOT}`。原失败attempt0在父根保留。当前固定训练绑定SHA：`{EXPECTED}`，5070项。根protocol.json、code、data、assets、原始结果均保持原样。

1. 先查看review/supervisor_exit.json、worker_exit.json、audit_exit.json，均exit0。当前训练不应重启；旧4800维持取消。
2. 主核验review/numeric_audit.json、补充review/baseline_numeric_audit.json、保存特征诊断review/cached_diagnostics.json、真实读图review/visual_acceptance.json均PASS。主审计原件里的actual_visual_pending:true是它执行当时的状态；最终读图凭证另存，不改旧文件伪装时间线。
3. review/supplement_input_manifest.json列补充审计所有输入SHA；review/artifact_manifest.json列交付稳定文件的路径、大小、SHA。使用review/verify_delivery.py可只读重核原5070项与交付文件，零模型前向、零优化、零生成。
4. 只读进度：`D:/CodexEnvs/classification/python.exe -B code/view_server.py --status`。此命令只读追加journal。不要重跑code/study.py、supervise.py或预检。当前没有自动恢复。
5. CPU核验环境为`D:/classification/教师接口试测_20261023/.venv/Scripts/python.exe`。如执行`-B review/verify_delivery.py`，仅校验SHA，不创建结果。baseline_audit.py和cached_diagnostics.py的输出采用排他新建，不能在交付目录直接重跑；若需独立复核，应在单独新审计副本内提供相同原始输入和空的审计输出位置，保留原目录只读。不要删除旧文件以强行覆盖。
6. 数据：data/train_full.json 275；train_few.json固定50/54框/0整图负例；development_labels.json 46/48框（36单框6多框4负图）。321源图SHA和整日期隔离已重核。data/text_conditions.json保留7句相关知识、无关、错误及未训练条件和文献/操作性规则边界。
7. 检测器每档24epoch，batch4，6次开发检查，选择较早最高全目标F1；few epoch24，full epoch12。checkpoints、selection、所有12份detector_predictions、两份feature_receipt及特征缓存保留。头只运行full M0/M1/M2各400；few三头未运行。
8. 全部预测不重推：头3份JSON×6条件×46=828；视觉2档×6检查点×46=552。补充逐图CSV选基线92+头828=920，保留空预测；坐标为440×440原图连续xyxy，非显示缩放坐标。阈值0.5、strict IoU>0.5、NMS0.3、上限10框不调参。
9. 真实执行：3168唯一完成；所有尝试3232完成含64重放；当前AMP跳步6、原轮1；累计合成成功优化3、额外溢出fixture优化0；真实预检0、语言生成0。旧实验数量不混入。
10. code/audit.py为原始主审计，未覆盖全部原始视觉基线；补充review/baseline_audit.py独立NumPy补齐。开发损失仅保存汇总，不能据此声称独立重算逐图损失或logits。所有核验均同作者本地，不称独立P2。
11. review_extension_source_binding.json/v2/v3保存review扩展来源。final_view_server.py只替换本任务7956只读查看服务；原code/view_server.py保留于/original，旧7946–7955不动。当前结果页7956根路径及/review/index.html均可访问。
12. 当前工程门槛未通过，不自动启动后续训练。完成回执见review/completion_receipt.json；跟进暂停状态见review/automation_pause_receipt.json及应用自动化卡片。
''')
    text('完成后接续说明.md','本轮计算、补充核验和4例真实浏览器读图已完成；engineering_decision.qualifying为空。禁止自动追加训练或重启当前/旧训练。交付报告为review/实证分析.md，最终状态见review/completion_receipt.json；跟进应暂停，等待人类新指示。原后续检查说明及原失败记录保留。\n')
    state=dict(state='COMPLETE_STOP_NO_QUALIFYING_SIGNAL',time=now(),root=str(ROOT),binding_sha256=EXPECTED,
               numeric_PASS=True,baseline_numeric_PASS=True,visual_PASS=True,qualifying=[],automatic_training_allowed=False,
               unique_updates=3168,all_attempt_completed_updates=3232,replayed_completed_updates=64,
               current_amp_skips=6,prior_amp_skips=1,report='review/实证分析.md',result_url='http://127.0.0.1:7956/',
               next_action='Pause heartbeat after final receipt; wait for human instructions')
    old=R/'work_status.json'
    history=R/'status_history';history.mkdir(exist_ok=True)
    with (history/'work_status_before_completion.json').open('x',encoding='utf-8') as f:f.write(old.read_text(encoding='utf-8'))
    old.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8')
    exclude={'review/artifact_manifest.json','review/completion_receipt.json','review/automation_pause_receipt.json','review/milestones.json','review/work_status.json'}
    files=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file():
            rel=p.relative_to(ROOT).as_posix()
            if rel not in exclude and not rel.endswith('.log') and not rel.startswith('logs/'):
                files.append(dict(path=rel,bytes=p.stat().st_size,sha256=sha(p)))
    dump('artifact_manifest.json',dict(time=now(),scope='Stable files of current attempt, excluding mutable status/milestones/logs and self-referential receipts; frozen external inputs remain in binding.json',files=files))
    print(json.dumps(dict(state='DELIVERY_PREPARED',artifact_files=len(files),numeric='PASS',visual='PASS',unique_updates=3168,actual_updates=3232,replayed=64)))


if __name__=='__main__':main()
