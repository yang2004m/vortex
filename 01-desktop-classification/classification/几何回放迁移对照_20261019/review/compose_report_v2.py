"""Chinese report from measured results and completed local QA only."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
import replay_experiment as x
import numpy as np


def main():
    summary=x.read(ROOT/'results/summary.json')
    numeric=x.read(ROOT/'review/result_verification.json')
    exports=x.read(ROOT/'review/export_audit.json')
    visual=x.read(ROOT/'review/actual_visual_review.json')
    assert numeric['status']==exports['status']==visual['status']=='PASS'
    assert visual['actual_views_opened']==14
    means=summary['mean_and_sample_sd'];a=means['ordinary_control_reused'];b=means['geometry_replay']
    historical=x.read(ROOT/'review/historical_g0_reference.json')
    difference=b['f1']['mean']-a['f1']['mean']
    diffs=summary['paired_differences']
    if all(r['replay_minus_control_f1']>0 for r in diffs):
        headline='几何回放在本次历史 39 图内部 OOF 对照中，三个固定微调种子的定位 F1 均高于普通 G1 微调。'
    elif difference>0:
        headline='几何回放的定位 F1 均值提高，但三个固定微调种子并非全部提高，不能称为一致改善。'
    elif difference<0:
        headline='本次几何回放没有提高定位 F1，三个种子均值低于普通 G1 微调；本轮未实现提高真实定位 F1 的目标。'
    else:
        headline='本次几何回放的定位 F1 均值与普通 G1 微调相同，未观察到均值收益。'
    control=[r for r in summary['prior_control_and_source_retention'] if r['stage']=='adapted']
    source=next(r for r in summary['prior_control_and_source_retention'] if r['stage']=='source')
    replay=summary['replay_retention']
    avg=lambda rows,k:float(np.mean([r[k] for r in rows]))
    control_curve=avg(control,'curve_pixel_f1');replay_curve=avg(replay,'curve_pixel_f1')
    control_angle=avg(control,'axial_mean_error_degrees');replay_angle=avg(replay,'axial_mean_error_degrees')
    geometry_better=replay_curve>control_curve and replay_angle<control_angle
    geometry_text=('曲线像素 F1 更高且无向方向平均角误差更低，回放确实改善了原合成任务上的几何保留。' if geometry_better else
                   '曲线像素 F1 与方向误差没有同时改善，不能据此声称本设置已经可靠保住几何能力。')
    if geometry_better and difference<=0:
        interpretation='保住合成几何输出并未转化为真实框定位收益。这表明仅修复该类遗忘不足以完成迁移；合成目标与真实局部涡旋语义、外观和尺度的差距仍需要另行检验。'
    elif geometry_better and difference>0:
        interpretation='本轮同时观察到几何保留改善和定位均值改善，支持将回放作为后续可行性版本保留。但它们同时发生不等于已证明“几何保留导致 F1 提高”，因为回放还增加了合成输入与计算正则化。'
    else:
        interpretation='本轮结果必须按几何保留与真实框定位两个不同任务解释，不能用其中一个较好的指标替代另一个。'
    stat=lambda m,k:f"{m[k]['mean']:.4f} ± {m[k]['sample_sd']:.4f}"
    lines=['# 几何回放迁移对照：本轮结果与分析','',headline,'',
           f"真实框定位 F1：普通 G1 为 **{a['f1']['mean']:.4f}**，几何回放为 **{b['f1']['mean']:.4f}**，差值 **{difference:+.4f}**（{100*difference:+.2f} 个百分点）。",'',
           '## 真实极光 OOF 结果','',
           '| 方法 | Precision（均值±种子样本SD） | Recall | F1 |','|---|---:|---:|---:|',
           f"| 普通 G1 微调，复用旧对照 | {stat(a,'precision')} | {stat(a,'recall')} | {stat(a,'f1')} |",
           f"| 同源 G1 + 几何回放 | {stat(b,'precision')} | {stat(b,'recall')} | {stat(b,'f1')} |",'',
           '| 微调种子 | 普通 G1 F1 | 几何回放 F1 | 配对差值 |','|---|---:|---:|---:|']
    for r in diffs:
        seed=r['seed'];ordinary=next(v for v in summary['seed_metrics'] if v['seed']==seed and v['arm']=='ordinary_control_reused');new=next(v for v in summary['seed_metrics'] if v['seed']==seed and v['arm']=='geometry_replay')
        lines.append(f"| {seed} | {ordinary['f1']:.4f} | {new['f1']:.4f} | {r['replay_minus_control_f1']:+.4f} |")
    lines += ['',
      '每个种子均池化全部 39 图、45 框的 TP/FP/FN，再算 F1=2TP/(2TP+FP+FN)。一对一匹配要求连续原坐标严格 IoU>0.5，置信度阈值 0.3、NMS IoU 0.3、top10，使用固定 final600。没有取折 F1 均值冒充池化 F1，没有选最好种子、阈值或权重。',
      '', '这些是既有 39 张正图和 45 个提供框；每图的模型未用其整日期组进行真实微调。图像已在此前反复被查看、用于流程研究，不是新的盲测。日期分组不能保证不同物理事件。三个种子来自同一份预训练源，只反映微调和抽样变化，样本 SD 不是独立事件置信区间。',
      '', f"历史较强参考也必须列出：之前仅框预训练的 G0 方案平均 F1 为 **{historical['mean_G0_F1']:.4f}**，本轮回放比它仅高 **{b['f1']['mean']-historical['mean_G0_F1']:+.4f}**（{100*(b['f1']['mean']-historical['mean_G0_F1']):+.2f} 个百分点），三个种子里有一个低于 G0。G0 是不同源预训练目标的历史参考，本轮没有重训它；相对 G1 的提升不能被写成几何方案已经明显优于这个更简单方案。",'',
      '## 合成几何能力保留','',
      '| 指标 | G1 源权重 | 普通 G1 微调（9模型均值） | 几何回放（9模型均值） |','|---|---:|---:|---:|',
      f"| 曲线像素 F1，固定 0.5 | {source['curve_pixel_f1']:.4f} | {control_curve:.4f} | {replay_curve:.4f} |",
      f"| soft Dice | {source['curve_soft_dice']:.4f} | {avg(control,'curve_soft_dice'):.4f} | {avg(replay,'curve_soft_dice'):.4f} |",
      f"| 前景/背景 BCE 均值之和，越低越好 | {source['curve_balanced_bce']:.4f} | {avg(control,'curve_balanced_bce'):.4f} | {avg(replay,'curve_balanced_bce'):.4f} |",
      f"| 无向方向 MAE（度），越低越好 | {source['axial_mean_error_degrees']:.3f} | {control_angle:.3f} | {replay_angle:.3f} |",
      f"| 合成框定位 F1 | {source['detection_f1']:.4f} | {avg(control,'detection_f1'):.4f} | {avg(replay,'detection_f1'):.4f} |",'',
      geometry_text,'',interpretation,'',
      f"另外，合成框检测 F1 从普通微调的 {avg(control,'detection_f1'):.4f} 降为回放后的 {avg(replay,'detection_f1'):.4f}。本轮没有对辅助合成图施加检测框损失，曲线/方向保留改善伴随原合成框任务性能下降。保留结论仅适用于测到的曲线与方向指标，不能扩展为完整源检测能力保留。",'',
      '几何指标来自完全相同的 256 张既有 arch_spiral 合成验证图，不是真实极光的曲线真值。原生成器仅筛选“被标为目标”的 family，并不保证普通非目标曲线也没有共享 family。曲线监督覆盖程序生成的可见曲线；方向为双角无向方向，不能解释为物理流速或涡量。上述 BCE 报告采用前景与背景均值之和，与上轮诊断相同；训练则对存在的类别取平均，数值相差约一倍不能混淆。',
      '', '## 这次实际改了什么','',
      '新臂重新从同一份 G1A0 源权重开始，复用 9 个已验收的普通 G1 微调结果作为对照。固定 3 日期折 × 种子26/42/2026 ×600 次 AdamW 更新，共新增 **5400 次正式更新**；小规模合成自检共14次非正式优化调用，未用于真实结果。DINO 始终冻结，只更新 decoder、detail、adapter 等原可学习参数。',
      '', '每步真实 batch4/micro2，真实抽样顺序与相应旧对照全部600步逐项一致。额外回放2张合成训练图，仅计算曲线 BCE 与有效方向损失，权重固定1，不加合成框检测损失。真实与辅助损失分别按完整有效 batch 的计数归一，累积后只更新一次。',
      '', '所有9个 final600锁定后才进行本轮真实OOF推理。缓存为3600张不同训练种子下的合成样本，每种子1200张，跨折复用，共产生10800次辅助图像呈现。seed2026回放与原源预训练分布及部分样本重合，这是回放而非新增未见数据。对照与新臂的真实更新步数相同，但新臂增加了合成前反向计算，**不能声称计算量匹配**。',
      '', '旧实验、源权重、原始图像与既有划分未改，没有恢复叫停的4380图图库。48个待审候选未充当负样本，也未伪造真实曲线或mask。',
      '', '## 检查与复现','',
      '本地合成 GPU 检查验证了：回放权重为0时与原更新及优化器逐位一致；完整batch与拆分batch的几何损失和梯度一致；空前景/空有效方向安全；保存恢复后的下一步模型、优化器与损失逐位一致；冻结编码器未更新。',
      '', '另一套程序以位掩码二分匹配重算234条两臂OOF记录、每种子池化指标和18条折指标；核对全部5400步真实抽样、整日期排除、来源与final SHA。另行在GPU重新严格加载9个新模型，复推117张真实OOF图和9×256=2304张合成图，重新计算几何指标，模型状态保持不变。',
      '', f"复推真实模型输出的最大绝对差为 {numeric['fresh_gpu_reinference']['maximum_output_absolute_difference']:.3g}。7幅图的彩色与灰度共14个视图已实际打开检查；PNG/PDF/SVG及灰度预览共28个导出通过严格文件审计，实际调用MiKTeX pdffonts检查7个PDF，字体已嵌入且无Type3。",'',
      '**审阅边界：这些新检查与训练代码出自同一作者。算式实现和新推理是分开的，但不能冒充新的独立审阅者 P1/P2。只记本轮训练与本地复核完成，不签发整体科研项目的独立最终验收。**',
      '', '核心文件：`protocol.json`、`results/binding.json`、`results/seed_metrics.csv`、`results/fold_metrics.csv`、`results/oof_source.csv`、`results/oof_records.json`、`results/retention/`、`review/result_verification.json`、`review/actual_visual_review.json`、`review/export_audit.json`。复现清单在本报告与检查结束后生成。',
      '', '## 本轮对项目目标的含义','',
      '本轮检验的是一个具体操作修正：真实框微调时保留合成几何监督。它没有实现“无向方向场路径连接/累计转向”的新算法，也不把一般的合成到真实流程或回放本身当成已验证的首创。',
      '', '当前数据均为正图，对框外预测的FP只相对于既有框定义；没有新的整图专家复核或确认负图，不能据此推断部署误报率。真正的事件外迁移、真实几何语义、额外计算正则化的混杂，以及论文创新性都没有被本轮单独证明。当前固定预算结束，不自动追加第三轮或反复在39图上追阈值。',
      '', '## 图件','']
    for name,title in (('fig1_real_oof','真实定位'),('fig2_retention','合成几何保留'),('fig3_training','训练损失')):
        lines += [f"![{title}]({(ROOT/'reports/figures'/f'{name}.png').as_posix()})",'']
    lines += ['四个样例按训练前固定的 SHA 排序选择，固定展示seed2026，不能当作代表性随机样本或只凭图件判断整体效果。','']
    for i in range(1,5):lines += [f"![预选样例{i}]({(ROOT/'reports/figures'/f'case_{i}.png').as_posix()})",'']
    path=ROOT/'reports/本轮结果与分析.md';body='\n'.join(lines)+'\n'
    if path.exists():assert path.read_text(encoding='utf-8')==body,'Existing report differs; create a separately versioned revision'
    else:path.write_bytes(body.encode('utf-8'))
    x.atomic_json(ROOT/'review/report_receipt.json',dict(report=x.entry(path),source_sha256=x.sha256(__file__),created_utc=x.utc_now(),primary_F1_difference=difference,geometry_improved_on_synthetic_task=geometry_better,independent_reviewer=False))
    print(headline);print(f"real_F1_control={a['f1']['mean']:.6f}; replay={b['f1']['mean']:.6f}; delta={difference:+.6f}")


if __name__=='__main__':main()
