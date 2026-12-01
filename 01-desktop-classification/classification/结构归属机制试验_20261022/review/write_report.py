"""Summarize frozen completed results after numeric and actual visual QA."""
from pathlib import Path
from datetime import datetime, timezone
import json
import csv
import hashlib

ROOT = Path(__file__).resolve().parent.parent


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pct(value):
    return f'{value * 100:.2f}%'


def main():
    protocol = read(ROOT/'protocol.json')
    decision = read(ROOT/'reports/decision.json')
    numeric = read(ROOT/'review/independent_results_numeric_v2.json')
    independent = read(ROOT/'review/independent_postrun_acceptance.json')
    cuda = read(ROOT/'review/cuda_replay_sample.json')
    exports = read(ROOT/'review/export_audit.json')
    visual = read(ROOT/'review/results_visual_acceptance.json')
    assert numeric['status'] == 'PASS_EXACT_CACHE_ARITHMETIC_CPU_FORWARD_DISCREPANCY_RETAINED'
    assert independent['status'] == 'PASS_NUMERIC_AND_SAME_MODE_SAMPLE_WITH_CPU_CROSS_DEVICE_LIMIT'
    assert cuda['status'] == exports['status'] == visual['status'] == 'PASS'
    assert numeric['verified_actual_training_updates'] == 9000
    assert numeric['scored_split_run_records'] == 54
    for rel, digest in visual['opened_file_sha256'].items():
        assert sha(ROOT/rel) == digest, rel
    for row in exports['files']:
        assert sha(ROOT/row['path']) == row['sha256'], row['path']
    binding = read(ROOT/'results/binding.json')
    for rel, digest in binding['files'].items():
        assert sha(ROOT/rel) == digest, rel
    with (ROOT/'reports/mean_metrics.csv').open(encoding='utf-8-sig', newline='') as f:
        means = list(csv.DictReader(f))
    with (ROOT/'reports/all_metrics.csv').open(encoding='utf-8-sig', newline='') as f:
        all_rows = list(csv.DictReader(f))
    assert len(means) == 12 and len(all_rows) == 54
    by_key = {(r['split'], r['arm']): r for r in means}
    lines = ['# 结构归属机制试验：完成报告', '',
             f'生成时间：{datetime.now(timezone.utc).isoformat()}。本报告只验收本轮有界机制实验，不代表整个极光项目完成。', '',
             '## 结论', '',
             ('预注册门槛通过。它仅支持继续研究这一训练约束，尚未证明原创性或真实极光迁移收益。' if decision['gate_passed'] else
              '预注册门槛未通过。本轮没有证实新增配对约束相对完整成员监督的稳定增量，停止本轮，不追加训练或挑阈值。'), '',
             '这不是原有约74.81%真实极光定位F1的复测。原模型、原数据、旧结果均未修改；本轮所有F1都是合成曲线的成员归属分数。', '',
             '候选约束使普通测试成员F1从28.60%升到31.71%，更长组合从20.09%升到23.75%；但核心“改变成员双视图联合正确率”全部为0，终点分类约为随机水平。现在更准确的判断是模型没有学会完整连接，不能据此建议扩大训练。', '',
             '## 我们究竟测试了什么', '',
             '输入是已经分好的理想曲线，每段给出8个坐标点、首尾方向、弧长和两个外观数值；起点和待判断终点也已显式标记。模型预测哪些曲线属于起点所在的整条路径，并据终点的同一成员分数输出分类。它不需要从照片中提取骨架，也不识别自然涡旋。', '',
             '每族有两个连接视图：改动中间连接后，起点至终点的类别保持相同，但两段主曲线的成员归属改变。这个设计检查“类别不变时，局部归属是否能随可见连接正确变化”。', '',
             '| 组别 | 训练监督 | 作用 |', '|---|---|---|',
             '| A | 只监督指定终点是否可达 | 分类诊断 |',
             '| B | A + 每个视图完整路径成员监督 | 主要对照 |',
             '| C | B + 改变成员的配对margin、稳定成员的一致性 | 候选约束 |', '',
             '三组共用相同模型、同seed初始化、逐步样本顺序、AdamW和1000步预算。C有额外损失计算，不是等FLOPs比较。三个seed是相同数据上的优化重复，不是三个独立数据集。', '',
             '## 实际结果', '',
             '| 测试条件 | 组别 | 成员F1 | 成员召回 | 终点分类准确率 | 改变成员双视图联合正确率 |',
             '|---|---|---:|---:|---:|---:|']
    labels = {'test': '普通未见组合', 'test_long': '更长未见组合',
              'test_split': '同物理曲线二分', 'test_appearance': '外观数值变化'}
    for split in labels:
        for arm in ('A', 'B', 'C'):
            r = by_key[(split, arm)]
            values = [pct(float(r[k])) for k in ('membership_f1', 'membership_recall',
                                                'class_accuracy', 'changed_main_joint_accuracy')]
            lines.append('| ' + ' | '.join([labels[split], arm] + values) + ' |')
    lines += ['', '成员F1按弧长计算：TP、FP、FN是有效曲线段弧长之和，F1 = 2TP / (2TP + FP + FN)。改变成员联合正确率要求同一物理曲线在两个视图的归属都判对；它不会被始终预测相同归属蒙混过关。', '',
              '训练集也没有学会完整连接：B的三个seed成员F1为31.85%、32.97%、17.20%；C为32.75%、33.37%、25.65%。九个模型的训练集改变成员联合正确率也全为0。因此不能把失败只解释成“遇到了未见测试组合”。']
    lines += ['', '以上是三个seed指标的均值；完整逐seed、训练集/验证集及测试数据见 all_metrics.csv，共54行。', '',
              '### 固定门槛逐项核对', '',
              '普通与更长组合必须分别满足：C−B联合正确率均值≥5个百分点，成员F1均值不下降，且至少2/3个seed联合正确率提高。', '',
              '| 条件 | 联合正确率C−B | F1 C−B | 联合正确率提高的seed数 | 通过 |',
              '|---|---:|---:|---:|---|']
    for g in decision['per_split']:
        lines.append(f"| {labels[g['split']]} | {g['mean_changed_joint_delta']*100:+.2f}个百分点 | {g['mean_f1_delta']*100:+.2f}个百分点 | {g['positive_seeds']}/3 | {'是' if g['passed'] else '否'} |")
    lines += ['', '## 应如何解释', '',
              '完整端点与方向的确定性追踪已在全部4096个视图上达到100%。其中二分和外观变化复用原测试族，不是独立新增样本。这个经典方法说明任务在给定理想图元条件下可解；神经网络任何小幅增益均不能冒充新推理算法。', '',
              'B与C都已经得到完整逐视图真值。C的对应关系没有增加单个视图答案的可辨识信息，可能只是提高了稀少改变成员的权重或margin。即使结果为正，仍需匹配改变成员重加权的对照，才能排除此解释。', '',
              '训练集也未学好，应先判为当前架构、优化预算或任务表示下的可学习性失败，不能直接称为泛化失败。共享分类/成员头也不等于证明“分类必须使用完整空间证据”：分类只读取指定终点的分数。', '',
              '将一段曲线拆成两段会改变token数量、坐标局部描述和softmax归一化；当前模型没有严格分段不变性。外观变化也只改两个数值，不检验真实图像的亮度稳健性。', '',
              '本轮没有频谱算子、linear attention或新结构计算规则；使用现有Transformer检验一种配对训练约束。不能据此宣称CVPR级创新、自然涡旋语义、真实极光F1改善或顶刊可接受性。', '',
              '## 执行与复核', '',
              '实际完成9个final1000模型、9000次优化更新；执行账本逐次begin/commit一致，无重放、无best权重选择、无追加轮次。预检优化更新为0。', '',
              '独立审计核对全部绑定文件、数据来源、逐步顺序/共同初始化、9个final完整键集严格重载及54份缓存指标重算。另对每个final的每个split首个族、两个视图做CPU前向抽查，不冒称全部推理重跑。原CPU跨设备1e-4误差门槛失败，原审计、错误和后续诊断均保留，没有事后改成CPU精确复现通过。', '',
              f"缓存指标重算最大差：{numeric['cached_metrics_max_absolute_difference']:.3g}；CPU抽样前向最大绝对误差：{numeric['CPU_final_forward_max_absolute_error']:.3g}，抽样判定未翻转。另由root用相同CUDA、float32、eval/no_grad、math SDP及batch16设置，对9final×6split的首16族重放，最大logit差为{cuda['maximum_logit_error']:.3g}、模型状态不变。这仍是抽样，不是全部推理重跑。", '',
              '预检图与两张结果图均保留PNG/PDF/SVG及灰度PNG。真实打开彩色/灰度结果完成读图；实际MiKTeX pdffonts检查3个PDF，无Type3，字体已嵌入。具体观察和文件SHA见review中的读图与导出审计记录。', '',
              '## 复查入口', '',
              '- all_metrics.csv：54行完整结果；mean_metrics.csv：12行三seed均值。',
              '- decision.json：固定门槛逐split/seed差值。',
              '- perturbation_drift.csv：按物理main_id、弧长加权对齐的概率漂移与翻转率。',
              '- figures/paired_results.png：普通/长组合全seed对比。',
              '- figures/fixed_case.png及fixed_case_source.csv：预先固定test族0、seed26的B/C预测，不是挑选的最好病例。',
              '- ../review/independent_results_numeric_v2.json、cuda_replay_sample.json、export_audit.json、results_visual_acceptance.json：数值、同模式抽样、真实字体与读图证据；v1失败另行保留。',
              '- ../results/复现清单.json：最终文件哈希与范围说明。', '']
    destination = ROOT/'reports/结构归属机制试验报告.md'
    assert not destination.exists(), 'Do not overwrite the report'
    destination.write_text('\n'.join(lines), encoding='utf-8')
    files = {rel: sha(ROOT/rel) for rel in binding['files']}
    for folder in ('code', 'data', 'results/runs', 'results/orders', 'reports'):
        for path in sorted((ROOT/folder).rglob('*')):
            if path.is_file():
                files[str(path.relative_to(ROOT))] = sha(path)
    for rel in ('protocol.json', '实验说明.md', 'launch.json', 'process.json',
                'pipeline_stdout.log', 'pipeline_stderr.log', 'results/binding.json',
                'results/execution_events.jsonl', 'results/pipeline_status.json',
                'results/launcher_exit_73188.json', 'results/study_lock.json',
                'review/independent_results_numeric_v2.json', 'review/independent_results_numeric_v2.py',
                'review/independent_results_numeric_v2_binding.json', 'review/independent_results_audit_failure_v1.json',
                'review/independent_postrun_acceptance.json',
                'review/cpu_forward_precision_diagnostic_v1.json', 'review/cpu_forward_precision_diagnostic_v1.py',
                'review/cuda_replay_sample.json', 'review/cuda_replay_sample.py', 'review/cuda_replay_source_binding.json',
                'review/export_audit.json', 'review/export_audit_failure_v1.json',
                'review/results_visual_acceptance.json', 'review/summarize_study.py',
                'review/audit_exports.py', 'review/write_report.py'):
        files[rel] = sha(ROOT/rel)
    repro = dict(scope=protocol['scope'], report_sha256=sha(destination),
                 binding_sha256=sha(ROOT/'results/binding.json'), verified_updates=9000,
                 rerun='Create a separate root; preserve the bound dataset/code/protocol. Existing run folders reject replay.',
                 metric_recompute='Independent audit script; full cache arithmetic, sampled CPU forward only.',
                 files_sha256=files)
    (ROOT/'results/复现清单.json').write_text(json.dumps(repro, indent=2, ensure_ascii=False), encoding='utf-8')
    acceptance = dict(status='bounded_study_complete', entire_aurora_project_complete=False,
                      candidate_gate_passed=decision['gate_passed'], verified_training_updates=9000,
                      numeric_audit='independent exact cache/final/ledger audit PASS; original CPU cross-device tolerance failure retained',
                      same_mode_replay='CUDA first16 families per split/final, maximum logit error 0; no updates',
                      visual_QA='actual color/grayscale inspection PASS', actual_pdf_font_audit='PASS, no Type3',
                      real_aurora_improvement_tested=False, novelty_established=False,
                      report_sha256=sha(destination), reproduction_manifest_sha256=sha(ROOT/'results/复现清单.json'))
    (ROOT/'review/study_acceptance.json').write_text(json.dumps(acceptance, indent=2), encoding='utf-8')
    print(json.dumps(acceptance, indent=2))


if __name__ == '__main__':
    main()
