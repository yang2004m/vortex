"""Compose the diagnostic report from frozen cached-result analysis."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import numpy as np

ROOT=Path(__file__).absolute().parent.parent
def read(rel):return json.loads((ROOT/rel).read_text('utf-8'))
def csvrows(rel):return list(csv.DictReader((ROOT/rel).open(encoding='utf-8-sig')))
def pct(v):return f'{100*v:.2f}%'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(4<<20),b''):h.update(block)
    return h.hexdigest()


def main():
    a=read('results/analysis.json'); pergt=csvrows('results/per_gt_diagnostics.csv')
    tolerance=read('results/localization_tolerance.json')
    bad=[r for r in pergt if r['cause']=='no_good_box_in_top10']
    wr=float(np.median([float(r['best_raw_width_ratio']) for r in bad]));hr=float(np.median([float(r['best_raw_height_ratio']) for r in bad]))
    late=[r for r in a['training_windows'] if r['window']=='last100']
    old=a['historical_G0_context'];g0=[r for r in old if r['arm']=='box_pretrained']
    current_mean=a['mean_official']['f1'];g0mean=float(np.mean([r['f1'] for r in g0]))
    trows='\n'.join(f"|{r['seed']}|{r['tp']}|{r['fp']}|{r['fn']}|{pct(r['precision'])}|{pct(r['recall'])}|{pct(r['f1'])}|{r['minimum_tp_for_70_at_current_fp']}（+{r['additional_tp']}）|" for r in a['target_70_arithmetic'])
    frows=[]
    for fold in range(3):
        rr=[r for r in a['fold_metrics'] if r['fold']==fold]
        frows.append(f"|{fold}|{rr[0]['images']}|15|"+' / '.join(str(r['tp']) for r in rr)+'|'+' / '.join(pct(r['f1']) for r in rr)+'|')
    report=f'''# 真实涡旋极光定位：F1瓶颈与冲击70%的方案

本次结论：仍有明确的工程改进空间，目前没有证据表明58.89%已经是任务上限。但现有证据也不能保证达到70%。最有力的线索是漏检、小目标尺度差异、框偏大与跨日期泛化不足。继续提高合成曲线识别分数，不能直接解决这些问题。

本次只读诊断没有训练、没有新增推理，也没有改变正式阈值或任何旧实验。新产物全部保存在本目录。统计来自历史39图45框的日期分组OOF，三个微调seed复用同一预训练来源。它们不是新的独立事件测试，更不是三个独立预训练种子。只有阳性图，尚不能验证真实阴性场景的误报水平。本次为同作者缓存重算与读图，不冒充独立审稿/P2。

## 1. 先核对F1公式和距离目标的差额

重新实现了最大基数一对一匹配，重建234条新旧预测列表及TP/FP/FN，全部与冻结结果一致。公式是 `F1 = 2TP / (2TP + FP + FN)`；每seed先池化39图计数，再计算F1。固定 `score >= 0.30`、严格 `IoU > 0.50`。没有把fold F1平均当成整体F1。

|微调seed|TP|FP|FN|精确率|召回率|F1|保持当前FP时，达到70%至少需要的TP|
|---|---:|---:|---:|---:|---:|---:|---:|
{trows}

三seed平均精确率{pct(a['mean_official']['precision'])}，召回率{pct(a['mean_official']['recall'])}，F1={pct(current_mean)}。当前限制主要是漏检。保持各seed误报数量不增加，需要再正确检出5–8个目标；如果把已有错框修正为正确框，同时减少FP，也能缩小差距。

即使凭空删除所有现有误报、但不增加TP，三seed F1也仅为{', '.join(pct(r['f1_if_all_current_fp_removed']) for r in a['target_70_arithmetic'])}，均低于70%。所以仅做误报过滤不足以达标。

还必须保留较强历史对照的上下文：简单box-pretrained G0的平均F1约{pct(g0mean)}，本轮{pct(current_mean)}只高{(current_mean-g0mean)*100:.2f}个百分点。相对普通G1对照的提升更明显，但不能据此宣称已获得稳定、显著的跨域优势。

## 2. 漏检到底发生在哪里

45个GT在三个seed下共135次评估，其中64次正确检出、71次漏检；这135次不是独立样本。71次漏检中：

- 47次：冻结的原始top10候选内，没有一个框达到IoU>0.50。
- 24次：已经有达到IoU要求的框，但置信度不足0.30。
- 本次这些FN没有归因于NMS或一对一竞争。

47次框不合格的漏检中，26次至少有一个候选中心落在GT框内。最高IoU候选的宽度中位为GT的{wr:.2f}倍，高度为{hr:.2f}倍；相比之下，正确检出目标对应比值约为1。这支持“部分位置已有响应，但尺度/中心回归不准”的判断，不能把全部漏检解释成完全没有看见目标。

反事实检查分别用真值修正候选的尺寸或中心，原始top10对GT的可匹配召回率从64.4%–66.7%提高到：尺寸修正80.0%–82.2%，中心修正84.4%–86.7%。这些使用真值的结果不能部署，不是新的模型成绩，只说明候选定位仍存在可优化空间。它们也不保证可学习到相同幅度。

## 3. 尺度不匹配是本次最具体的可行动发现

真实45框按实际预处理缩到224输入后，宽高中位数为24.35×22.13像素；56×56输出图上仅约6.09×5.53个格点。在冻结DINOv2 S/14分支里，其宽高仅约1.74×1.58个patch；虽然CNN detail分支提供细节，语义分支可见的局部形态仍较粗。

逐份核验1800个已签名合成回放缓存，覆盖3600张合成图、2275个合成目标实例。其目标框中位数约58×58像素；面积平方根中位数58.33，真实框22.82，线性尺度约为2.56倍。

这里比较的是几何支撑范围，不是宣称合成框等同真实语义。本轮回放只用了所有可见曲线/方向监督，没有用这些合成目标框做检测损失；所以尺度差异是训练支撑与源概念的警示，尚未通过因果对照证明它就是框偏大的原因。不能直接用45个跨fold真值去拟合下一轮生成器：每fold的尺寸参数只能来自该fold的训练组。

## 4. 低分集中在特定日期折，随机换seed不能解决

|日期fold|图数|GT数|TP：seed26 / 42 / 2026|fold F1：seed26 / 42 / 2026|
|---|---:|---:|---|---|
{chr(10).join(frows)}

fold0在三个seed下都只检出3–4/15个GT。45个独立GT中有19个在三个seed下全部漏检，其中10个来自fold0；15个GT则在三个seed下全部检出。这是稳定的难例分布，不只是单个随机seed表现差。

fold0真实框宽度中位18.81像素，另两fold为23.68和27.67像素；但三个fold面积平方根中位差异较小（21.88、22.29、24.13）。因此不能仅凭尺寸解释fold0崩溃，外观、部分弯曲、背景纹理、日期来源差异及标注语义都值得进一步核查。不得删除这个fold后报告更高F1。

## 5. 阈值和更多训练轮数的作用有限

在冻结top10及固定NMS0.30下，穷举1058个共同标量阈值断点。事后最有利的共同阈值约0.10483，三个seed平均F1仅{pct(a['posthoc_best_shared_threshold']['mean_f1'])}。即使每个seed单独事后挑阈值，最高也仅{', '.join(pct(r['f1']) for r in a['posthoc_best_individual_thresholds'])}。这是使用全部历史结果挑选的乐观诊断，不能用作新验证成绩，正式阈值仍为0.30。

每折训练图仅25–27张，无真实图增强；600次更新、batch4意味着约2400次有标签图呈现，平均每图约89–96次。最后100步平均真实检测损失为{min(r['real_detection_loss'] for r in late):.3f}–{max(r['real_detection_loss'] for r in late):.3f}，训练GT位置宽高MAE为{min(r['width_height_mae_input_pixels'] for r in late):.2f}–{max(r['width_height_mae_input_pixels'] for r in late):.2f}输入像素。此MAE是训练GT位置的回归损失换算，不是训练集端到端检测F1。低训练损失加跨日期差异，更值得先检查泛化与任务设计，而不是首先增加步数。

## 5b. 对“适量画大、画小没问题”的补充核查

这个需求对应“位置命中”与“边界贴合”的区分。置信度阈值决定是否输出候选；IoU匹配阈值决定现有框如何计分；NMS阈值用于抑制重复候选。当前中心点检测器的宽高来自回归分支，降低置信度阈值不会直接缩放同一个框。旧CAM按热图阈值截区域取框时，热图阈值则确实会改变区域边界，不能把两种机制混为一谈。

IoU>0.50本来就容许一定大小偏差：中心对齐、宽高均为GT的1.2倍时，IoU约0.694；但都变成1.5倍时，IoU只有0.444，即使位置大致正确也会判成错框。真实框较小时，几个像素的偏移叠加尺寸误差就可能越过0.50边界。

固定当前权重、预测、score0.30及NMS0.30，只改变补充诊断的匹配判据：

|判据|seed26 F1|seed42 F1|seed2026 F1|三seed平均F1|
|---|---:|---:|---:|---:|
|严格IoU>0.50（原正式成绩）|55.07%|61.33%|60.27%|{pct(tolerance['mean_f1']['strict_iou_gt_0p5'])}|
|较宽松IoU>0.30（事后补充）|57.97%|72.00%|68.49%|{pct(tolerance['mean_f1']['relaxed_iou_gt_0p3'])}|
|预测框中心在GT内，一对一匹配（事后补充）|57.97%|72.00%|68.49%|{pct(tolerance['mean_f1']['predicted_box_center_inside_gt'])}|

后两行在本次缓存中计数碰巧相同，并非两种规则普遍等价。中心判据不评估框范围是否合理；中心是由原坐标裁剪后预测框重建，不能冒充模型未裁剪的原始中心。仍保留未匹配预测的FP惩罚，不能只看命中而忽略乱画。

这说明边界贴合要求使当前F1减少约7.26个百分点；但放宽后平均仍为66.15%，真实漏检问题依然存在。原严格F1仍为58.89%，不能把放宽评分后的数值写成模型性能提升。若应用主要要求大致定位，可以在后续方案中事先规定“中心命中+范围容差+误报”作为主要任务指标，同时并列报告严格IoU指标；具体容差应由实际需求确定，不能为了70%反推。

## 6. “识别曲线”与“识别涡旋”之间仍缺一个任务环节

当前实现是曲线/双角方向输出，经geometry adapter融合进入中心与框预测。没有显式实现路径连接、累计转向、绕转中心一致性或全局涡旋结构判别。合成辅助标签覆盖所有可见曲线；学会一段弧线的方向，并不自动学会哪些弧段组合才是需要定位的涡旋。

真实GT区域内的平均曲线响应，在TP与“top10没有合格框”的FN里都约0.34；而对象中心置信度差别很大。这里没有真实曲线mask，不能把响应当作曲线准确率，也不能据此证明几何特征在真实域正确。它只提示通用亮弧响应尚不足以承担目标判别。

合成目标还要求相当充分的绕转与径向变化，而已有真实框可能包含局部、遮挡或不完整形态；两者的概念一致性需要专业判据核实，不能直接按弯曲程度造新真实标签。编码器仍冻结，本轮主要更新解码器与adapter，也不能描述为已经大规模改写通用编码器的极光知识。

## 7. 下一轮的优先顺序

第一优先：检验高分辨率是否改善小目标定位。做224与448的单因素对照，保留相同源权重、日期组、seed、600步、回放规则和正式计分。448必须同步支持动态DINO token网格、112×112输出、目标编码及坐标单位，保留224模式的数值一致性；不能只把图片放大或直接重用56网格常量。先做RTX2060 6GB显存和microbatch归一化预检。复用224对照须先证明新224实现与冻结实现等价。

第二优先：完善检测目标与训练配方。当前宽高损失按224做绝对L1归一，未直接优化IoU；相同绝对误差会让小框损失更多IoU。应单独检验相对尺寸/IoU损失，再单独检验图像与框同步变换的90度旋转、翻转和适度光度增强。[GIoU原始论文](https://arxiv.org/abs/1902.09630)讨论了参数距离与IoU目标之间的差异；[Torchvision官方示例](https://docs.pytorch.org/vision/main/auto_examples/transforms/plot_transforms_e2e.html)展示了图像与框联合变换。这些是方法依据，不是本数据会涨分的保证。

同时需要一个成熟检测器的有监督迁移基线，例如官方COCO权重的[Faster R-CNN FPN v2](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.fasterrcnn_resnet50_fpn_v2.html)，在相同日期fold和固定评分下判断瓶颈是否来自目前较弱的自建检测头。之后把几何能力作为可消融的约束/分支接入，而不是将全部检测能力寄托在曲线辅助头上。其6GB可行性和本地版本接口仍须预检，不能借用COCO指标推断极光表现。

第三优先：改进合成到真实的任务桥梁。生成器应覆盖训练fold所支持的小目标尺度、模糊、断裂、遮挡和背景；几何任务应进一步表达候选框内弧段之间的空间组织，区分局部弧线与涡旋结构。该创新方向尚未实现/证实，须与检测配方收益区分。若引入真实背景，不能把未经审核的图当成无目标。48张候选仍未人工审核，不能直接作为正/负真值。

用于下一轮高分辨率验证的具体预算和门禁已写入 `next_round_design.md`；本次没有启动该轮训练。后续若继续迭代，全部仍是已反复查看历史39图的探索。达到这39图上的70%，也必须再用新日期、经审核正负样本验证，才能支持论文中的泛化主张。

## 8. 可复查图与数据

![瓶颈总览](figures/bottlenecks.png)

图1：a显示各fold三个微调seed的实际F1；b是事后阈值扫描，不代表选择后的正式成绩；c比较真实框与当前合成回放目标的尺度，二者标签语义不同；d每个点对应一个真实GT，纵轴为三个seed最佳原始候选IoU的中位数。没有独立样本显著性检验或置信区间。

![三类漏检病例](figures/diagnostic_cases.png)

图2：固定seed2026、fold0，按失败类型事后选取，不能当作代表性效果展示。蓝色实线是已有GT；橙色虚线是最高IoU原始top10候选，未必通过0.30阈值。a：分数0.463但IoU0.488；b：IoU0.736但分数0.028；c：最佳候选IoU0.069、分数0.015。显示裁剪仅用于读图，模型推理始终使用完整原图，没有用GT辅助推理。

`results/analysis.json`保存全部结论；`per_gt_diagnostics.csv`记录135条逐GT诊断；`unique_gt_stability.csv`记录45个唯一GT；阈值、fold、反事实定位、误报、合成尺度、训练窗口均有独立CSV。所有输入签名在 `review/input_manifest.json`，最终文件清单见 `results/reproduction_manifest.json`。两图共4个最终彩色/灰度视图须真实打开复核，PNG/PDF/SVG及实际PDF字体检查记录在review下。
'''
    (ROOT/'reports/为什么F1低及冲击70的方案.md').write_bytes(report.encode('utf-8'))
    # Verify original inputs again after analysis/rendering. Never modify them.
    inputs=read('review/input_manifest.json')['files']
    for x in inputs:
        p=Path(x['path']);assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],str(p)
    check=dict(status='PASS_LOCAL_CACHED_ANALYSIS',created_utc=datetime.now(timezone.utc).isoformat(),
        input_signatures_reverified=len(inputs),official_prediction_lists_recomputed=234,
        per_gt_seed_records=135,unique_gt=45,synthetic_cache_batches=1800,optimizer_updates=0,new_inference=0,
        old_results_unchanged=True,independent_reviewer=False,overall_project_target_70_achieved=False,
        visual_review_file='review/final_visual_review.json',report='reports/为什么F1低及冲击70的方案.md')
    (ROOT/'review/local_analysis_acceptance.json').write_bytes(json.dumps(check,ensure_ascii=False,indent=2).encode('utf-8'))
    print('Report written; all',len(inputs),'original input signatures reverified unchanged.')


if __name__=='__main__':main()
