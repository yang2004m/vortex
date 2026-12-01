"""Read historical local records and export tables. No model loading or new scoring."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import hashlib
import json
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OLD = ROOT / "classification"
SOURCES = {}
ROWS = []


def read(p):
    p = p.resolve()
    data = p.read_bytes()
    SOURCES[str(p)] = {"path": str(p), "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
    return data.decode("utf-8-sig", errors="replace")


def csvread(p):
    return list(csv.DictReader(read(p).splitlines()))


def pct(v):
    return f"{float(v) * 100:.2f}%"


def link(p, name="来源"):
    return f"[{name}]({p.resolve().as_posix()})"


def table(headers, rows):
    clean = lambda x: str(x).replace("|", "／").replace("\n", " ")
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
                      + ["| " + " | ".join(clean(x) for x in row) + " |" for row in rows])


def add(group, model, task, accuracy="", final_accuracy="", precision="", recall="", f1="", sd="", scope="", note="", source=""):
    ROWS.append({"记录组": group, "模型或版本": model, "任务": task, "分类最佳准确率百分数": accuracy,
                 "分类末轮准确率百分数": final_accuracy, "定位精确率百分数": precision,
                 "定位召回率百分数": recall, "历史定位F1百分数": f1, "F1样本标准差百分点": sd,
                 "数据与口径": scope, "限制或备注": note, "证据文件": source})


# Explicitly different directories/runs are kept separate.
configs = [
    ("ResNet18", OLD / "result/aurora_resnet18/resnet_resnet18_aurora_20251212_173700_train.log", "resnet", 92.24, "20轮；最佳验证准确率，不是定位准确率"),
    ("ResNet18 CAM候选", OLD / "result/aurora_resnet_cam/resnet_cam_resnet18_aurora_20251212_180713_train.log", "resnet", 91.60, "20轮；旧定位入口实际使用Grad-CAM，不能直接认定统一CAM结果"),
    ("纯空间ViT（调整前/VIT）", OLD / "VIT/result/调整前/VIT/trainlog.txt", "done", 69.77168949771689, "100轮；原日志验证类别计数492/603"),
    ("TS-CAM（调整前/TSCAM）", OLD / "VIT/result/调整前/TSCAM/trainlog.txt", "done", 59.54337899543379, "100轮；与TS-CAM目录下的另一份日志分开"),
    ("旧P2（调整前/p2）", OLD / "VIT/result/调整前/p2/trainlog.txt", "done", 74.15525114155251, "100轮；不能与440灰度P2或论文权重混用"),
    ("P2/PPCAM存档（p2_440_22）", OLD / "VIT/result/p2_440_22/trainlog.txt", "done", 78.35616438356164, "100轮；epoch96保存最佳；验证类别计数460/635；非已闭环的论文87.36%权重"),
    ("BackgroundCAM（B-CAM候选）", OLD / "BackgroundCAM/ckpt_cls/AuroraBinary/backgroundcam_wsolsystem_resnet50_SEED26_BS32_2025-12-23-22-12/Log_2025-12-23-22-12.txt", "background", 59.54, "最佳记录epoch32；方法与论文B-CAM身份仍需追溯"),
    ("TS-CAM（224_tscam目录）", OLD / "TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_tscam/Log_2025-12-15-10-44.txt", "ts", 60.457, "记录至epoch54中途；53次完整验证；不能称完成计划60轮"),
    ("TS-CAM目录CLS变体", OLD / "TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_CLS_SEED26_BS32_2025-12-17-12-18/Log_2025-12-17-12-18.txt", "ts", 74.703, "记录有35次验证；目录变体，不自动等同标准纯ViT"),
    ("TS-CAM目录P2变体", OLD / "TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_p2/Log_2025-12-16-21-33.txt", "ts", 64.475, "记录有53次验证；与调整前/p2及p2_440_22均不同"),
    ("TS-CAM目录“没有psam”变体", OLD / "TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_没有psam/Log_2025-12-29-19-09.txt", "ts", 60.365, "记录有60次验证；不能仅由名称认定严格单因素消融"),
]
classification_rows = []
for name, p, mode, expected, note in configs:
    text = read(p)
    if mode == "done":
        matches = re.findall(r"\[DONE\]\s*best_acc:\s*([0-9.]+)", text)
        assert len(matches) == 1
        value = float(matches[0]) * 100
    elif mode == "resnet":
        matches = re.findall(r"Best Val Acc:\s*([0-9.]+)%", text)
        assert matches
        value = max(map(float, matches))
    elif mode == "background":
        matches = re.findall(r"Best acc=([0-9.]+)", text)
        assert matches
        value = max(map(float, matches))
    else:
        matches = re.findall(r"Val Epoch:[^\n]*?Acc@1\s+([0-9.]+)", text)
        assert matches
        value = max(map(float, matches))
    assert abs(value - expected) < 0.000001, (name, value, expected)
    classification_rows.append([name, f"{value:.2f}%", note, link(p, "原日志")])
    add("本地原始分类日志", name, "图像分类", accuracy=f"{value:.6f}",
        scope="历史验证；多份记录写4380/1095，但不保证逐图划分一致", note=note, source=str(p))

manifest = OLD / "审计报告/BASELINE_MANIFEST.md"
read(manifest)
classification_rows.append(["CATR", "未核定", "存在两个权重候选，来源与配置未闭环；不填写猜测成绩", link(manifest)])
add("本地原始分类日志", "CATR", "图像分类", note="未核定；两个权重候选，不用论文值补空缺", source=str(manifest))

agg_path = OLD / "补充实验_任务1_2_4_5/reports/tables/training_aggregate.csv"
agg = csvread(agg_path)
structure_rows = []
for key, name in [("spatial_only", "仅空间注意力"), ("channel_only", "仅通道注意力"),
                  ("spatial_channel", "串行空间＋通道"), ("parallel_spatial_channel", "并行空间＋通道")]:
    best = next(r for r in agg if r["variant"] == key and r["checkpoint_kind"] == "best")
    final = next(r for r in agg if r["variant"] == key and r["checkpoint_kind"] == "final")
    assert best['n_seeds'] == final['n_seeds'] == '3'
    best_string = f"{100*float(best['accuracy_mean']):.2f}±{100*float(best['accuracy_std']):.2f}%"
    final_string = f"{100*float(final['accuracy_mean']):.2f}±{100*float(final['accuracy_std']):.2f}%"
    structure_rows.append([name, best_string, final_string, "3；26/42/2026"])
    add("2026-10-14结构分类对照", name, "图像分类", accuracy=best_string, final_accuracy=final_string,
        scope="历史4380训练/1095验证；100轮；均值±样本SD", note="best由验证选择；final为末轮；不是独立事件泛化",
        source=str(agg_path))

loc_path = OLD / "补充实验_任务1_2_4_5/reports/tables/localization.csv"
loc = [r for r in csvread(loc_path) if r['cohort'] == 'legacy_checkpoint' and r['class_strategy'] == 'fixed'
       and r['condition_config'] == 'clean' and r['image_count'] == '39' and r['gt_count'] == '45'
       and 'localization_fixed_vortex' in r['source_file']]
assert len(loc) == 4 and all(r['checkpoint_id'].startswith('f82099d596dd') for r in loc)
map_names = {'M0_SAF_only': 'SAF', 'M1_SA_x_SAF': 'SA×SAF', 'M2_PSA_only': 'PSA', 'M3_PSA_x_SAF': 'PSA×SAF（PPCAM式重建）'}
loc_rows = []
for r in loc:
    name = map_names[r['map']]
    loc_rows.append([name, pct(r['precision']), pct(r['recall']), pct(r['f1'])])
    add("旧p2权重的定位图重建", name, "弱监督定位诊断", precision=pct(r['precision']), recall=pct(r['recall']), f1=pct(r['f1']),
        scope="39图45框；固定涡旋类1；热图阈值0.2；strict IoU>0.5；无分类门控",
        note="历史内部诊断；不复现论文150图；不能把当前重建源码当原运行身份", source=str(loc_path))

cv_path = OLD / "形态到极光定位桥梁_20261018/results/legacy39_cv/summary.json"
hr_path = OLD / "高分辨率真实定位对照_20261019/results/summary.json"
cv = json.loads(read(cv_path))['three_seed_mean_and_sample_sd']
hr = json.loads(read(hr_path))['mean_and_sample_sd']
vision_rows = []
for name, values, p, note in [
    ("DINOv2＋仅框预训练＋224真实框微调", cv['box_pretrained'], cv_path, "三种微调种子共享同一源预训练"),
    ("DINOv2＋几何预训练＋224真实框微调", cv['geometry_pretrained'], cv_path, "几何预训练未优于仅框预训练"),
    ("DINOv2＋几何回放＋224", hr['geometry_replay224_reused'], hr_path, "历史回放对照复用"),
    ("DINOv2＋几何回放＋448适配", hr['geometry_replay448'], hr_path, "整套分辨率适配；不仅改变像素；真实框监督"),
]:
    ps, rs, fs = [pct(values[k]['mean']) for k in ('precision', 'recall', 'f1')]
    sd = 100 * values['f1']['sample_sd']
    vision_rows.append([name, ps, rs, f"{100*values['f1']['mean']:.2f}±{sd:.2f}%"])
    add("2026-10-19纯视觉真实框路线", name, "有框监督定位", precision=ps, recall=rs, f1=fs, sd=f"{sd:.6f}",
        scope="历史39正图45框；3日期折OOF；3微调种子；固定score0.3/NMS0.3/strict IoU>0.5/final600",
        note=note+"；已有数据反复用于开发；非新事件盲测", source=str(p))

paper_path = ROOT / "2026_Patch_Pattern_Coupled_Attention_Map_for_Weakly_Supervised_Localization_of_Aurora_Vortex_Structures/main.tex"
paper_text = read(paper_path)
paper_rows = []
for name in ('CAM', 'B-CAM', 'TS-CAM', 'CATR', 'PPCAM'):
    prefix = name + (' (Ours)' if name == 'PPCAM' else ' \\cite')
    lines = [line for line in paper_text.splitlines() if line.startswith(prefix)]
    assert len(lines) == 1
    nums = [float(v.strip().rstrip('\\').strip()) for v in lines[0].split('&')[1:]]
    assert len(nums) == 4
    paper_rows.append([name] + [f'{v:.2f}%' for v in nums])
    add("论文原稿表格_未完成来源闭环", name, "论文宣称的分类与定位", accuracy=f"{nums[0]:.2f}%", precision=f"{nums[1]:.2f}%",
        recall=f"{nums[2]:.2f}%", f1=f"{nums[3]:.2f}%", scope="原稿称5475训练/603验证/150定位图；不能按本地4380/1095与39图复现认定",
        note="仅照录原稿；没有据此确认性能或论文checkpoint", source=str(paper_path))

body = f"""# 不使用Qwen的历史模型：性能表与二区投稿评估

整理日期：2026-10-27，Asia/Shanghai。本次只读取原始日志、既有CSV/JSON和论文源文件，没有加载权重、训练、生成预测或重新匹配框。下列F1均摘录已有历史结果，不为当前新方案计算F1。

**核心判断：不使用Qwen也可以形成有价值的论文；现有纯视觉结果具有继续整理和补证据的基础，但不能把“有机会投应用类二区”写成“当前已经达到录用水平”。** 分区需要按投稿年份、具体学科和学校采用的中科院/JCR口径另查，本报告不指定任何期刊当前为二区。

## 一、最早模型的本地分类日志

这些是各自记录的最佳验证准确率。总图数相同不等于逐图划分相同；不能据此无条件横向排名。

{table(['模型或版本', '最佳验证准确率', '状态与边界', '证据'], classification_rows)}

本次另核出更早的ViT、TSCAM、P2的三个100轮日志，补足此前全历史汇总中“纯ViT成绩未核定”的空白。旧历史文件保持不变，本报告单独提供新读取证据。

例如，“调整前/VIT”写验证类别计数492/603，而“p2_440_22”写460/635；两者总计均为1095。训练类别计数也不同。不能用相同总样本数认定同一评价集，更不能直接从92.24%与78.36%推出模型方法优劣。

## 二、后来的四种结构对照

2026-10-14启动、10-16报告，四种结构各三个训练种子，100轮。以下直接摘录已有training_aggregate.csv。

{table(['结构', '最佳权重Acc均值±SD', '末轮Acc均值±SD', '种子'], structure_rows)}

来源：{link(agg_path)}。该表中的“仅空间”是当时Block2拓扑下的消融实现，不应自动等同最早标准CLS头ViT。当前结果不支持声称串行空间＋通道优于并行；三个种子仅描述训练波动。旧train/val存在同源帧相关，不能作为跨事件泛化证据。

## 三、现存P2权重的四种定位图重建

权重SHA前缀f82099d596dd；同一39图、45框，固定目标类1，热图阈值0.2，严格IoU>0.5，不用分类门控。

{table(['定位图', '历史Precision', '历史Recall', '历史F1'], loc_rows)}

来源：{link(loc_path)}。这是对现存权重进行的历史统一诊断。**PSA×SAF的4.36%不能解释为已证明原论文PPCAM方法只达到这个水平**：论文权重、原始150图定位集和运行源码没有闭环；当前重建图和评价样本与原稿不同。该数字同样不能被原稿79.51%替换。

## 四、转向Qwen前的DINOv2纯视觉定位

冻结DINOv2 ViT-S/14，训练细节分支、adapter、decoder和检测头；使用真实框监督。39张历史正图、45框，按日期分组的3折OOF，每个微调种子汇总全部留出图后计算原指标；表为已存三种子均值及F1样本标准差。

{table(['方案', '历史Precision均值', '历史Recall均值', '历史F1均值±SD'], vision_rows)}

来源：{link(cv_path, '桥梁阶段JSON')}；{link(hr_path, '分辨率适配JSON')}。

448版本三个微调种子的既有F1分别为74.42%、70.45%、79.55%；74.81%是均值。三个微调种子共享同一源预训练，不是三次独立预训练。39图已反复查看和用于开发，28个日期组不代表28个独立物理事件；只有正图也不能推出部署负图误报率。

这条路线有真实框监督，与仅图像级监督的PPCAM成本不同，不能把74.81%与4.36%的差值全部归于新结构。448同时改变网格、输出分辨率、宽高解码及损失/峰窗约定，也不能把收益全归于增加像素。

## 五、原论文中的表格：保留原值，明确未闭环

{table(['原稿方法', 'Acc', '定位Precision', '定位Recall', '定位F1'], paper_rows)}

来源：{link(paper_path, '原稿Table location_results')}。这些是原稿记载，不是本次确认的实测成绩。特别是PPCAM的87.36%与本地p2_440_22日志78.36%不同，79.51%与39图重建评价也不同。找不到确切来源时应保留为未核实或在新论文中用有完整证据的新实验替代，不能取更好看的数值。

## 六、我的投稿判断

### 可以继续的理由

1. 纯视觉方法仍然能回答真实极光图像分析问题，不需要为了投稿强行引入大语言模型。已有分类、定位、种子对照与原始预测记录，可以形成可复核的研究基础。
2. 与Qwen之前最早的分类存档相比，DINOv2真实框路线已经形成明确定位任务与较完整的配对结果，适合继续检查新日期泛化和困难负例。
3. 已有研究采用二阶卷积与通道注意力、Pyramid Vision Transformer以及轻量注意力进行极光图像分析，说明这类纯视觉问题仍在发表；这些先例不证明本项目新颖性，也不代表它们均为当前二区。

### 当前最影响投稿的四个问题

| 问题 | 目前证据 | 投稿前优先处理 |
|---|---|---|
| 数据独立性 | 旧分类划分存在同源相关；39图多轮开发；新annotations_all也有跨原划分同源 | 固定按原始帧和日期/可用事件分组的新研究划分；评价样本先建立真值、封存再预测；按历史使用如实命名 |
| 标签完整与定义 | 旧框可能漏目标；图像类别、检查框与区域判断不同 | 专家确认区域定义与完整性；未知区域保留未知；补明确非涡旋、普通弧和模糊例 |
| 可核查的结果来源 | 原稿与现存日志/集合不一致 | 原稿数字追溯或用新冻结实验替代；统一输入、阈值、监督预算和权重选择，保存全部原始预测 |
| 方法贡献与对照 | 高分辨率有效，但属于整套适配；一些几何/配对改动没有稳定收益 | 选一个明确机制，做同数据同监督的标准视觉基线、必要消融、训练波动及耗时/参数对照；不靠堆模块论证 |

如果聚焦弱监督PPCAM论文，应证明在相同图像级监督下，相比适当的弱监督基线确有稳定收益，并解决原稿结果来源。不能拿使用人工框训练的检测器当成同成本弱监督方法。

如果聚焦DINOv2定位论文，我更建议把448版本作为候选基础，先建立可信的新评价与强基线，再决定哪个改进值得成为主贡献。仅使用DINOv2、加adapter或提升分辨率，本身不足以宣布方法创新成立。

按您当前要求，新实验仍可采用人工核查；但正式论文应有预先统一口径、可复核的真值和系统汇总。可以讨论匿名人工判断、明确样本上的通过数/分母/区间及证据审核，不强行要求重新启用您取消的检测F1。只放几张成功例或作者口头感觉，不足以支持总体性能结论。

单帧静态图像的结论限定为光学形态；不能由框直接证明物理旋转、速度、涡量或磁层机制。

### 与近期工作的位置

- 2024年[二阶卷积与通道注意力的极光分类论文](https://www.mdpi.com/2072-4292/16/17/3178)，Remote Sensing。引用其研究内容作为纯视觉先例，不照搬任务准确率做跨数据集排名。
- 2026年[Enhanced all-sky Aurora image classification using pyramid vision transformer and contrastive background contextual transforms](https://www.sciencedirect.com/science/article/abs/pii/S1568494625017843)，Applied Soft Computing，189，114471。出版社检索摘要报告PVT及背景变换在OATH上分类；分类任务不等于本项目涡旋定位。
- [Loosen Attention: Integrating localized channel and coarse spatial attention for enhanced analysis of complex aurora images](https://www.sciencedirect.com/science/article/abs/pii/S0952197625019098)，出版社检索内容涉及轻量空间/通道注意力，以及分类与检测，提示“空间＋通道注意力用于极光”本身不是充分的新颖性主张。

以上以出版社可检索的摘要/文章信息核对研究方向，没有声称已获取全部全文或核实其当年分区。

**建议：如果目标是应用类二区，可以优先把一条纯视觉路线的数据、来源和对照补扎实。当前应定位为“有投稿潜力，证据尚需补齐”，不承诺录用，也不据此中止或启动任何Qwen实验。**

## 七、交付与边界

“性能总表.csv”把以上各表放在一张可筛选表中，通过记录组和任务列区分口径；不能直接按不同任务的数值统一排名。“来源核查.json”保留读取文件的SHA。“原始日志提取.json”保留各分类日志实际提取值及状态。

本次新增训练0、GPU前向0、模型推理0、匹配评价0；原始实验、权重、数据及历史汇总文件均未改动。
"""

(HERE / "纯视觉模型性能与二区投稿评估.md").write_text(body, encoding="utf-8")
with (HERE / "性能总表.csv").open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(ROWS[0]))
    writer.writeheader()
    writer.writerows(ROWS)
(HERE / "原始日志提取.json").write_text(json.dumps([r for r in ROWS if r['记录组'] == '本地原始分类日志'], ensure_ascii=False, indent=2), encoding="utf-8")
for entry in SOURCES.values():
    assert hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest() == entry['sha256']
assert len(ROWS) == 29, len(ROWS)
with (HERE / "性能总表.csv").open(encoding="utf-8-sig", newline="") as f:
    check = list(csv.reader(f))
assert len(check) == 30 and all(len(r) == len(check[0]) for r in check)
receipt = {"state": "HISTORICAL_REVIEW_COMPLETE", "time_local": datetime.now(timezone(timedelta(hours=8))).isoformat(),
           "table_rows": len(ROWS), "source_files": list(SOURCES.values()), "source_files_unchanged": True,
           "model_loads": 0, "GPU_forwards": 0, "training_updates": 0, "new_predictions": 0,
           "new_box_matching_or_per_run_F1_computation": False, "historical_metrics_only": True,
           "journal_quartiles_verified": False,
           "artifacts": [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                         for p in sorted(HERE.iterdir()) if p.is_file() and p.name != '来源核查.json']}
(HERE / "来源核查.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps({"table_rows": len(ROWS), "source_files": len(SOURCES), "sources_unchanged": True,
                  "new_training_or_evaluation": False, "source_extracts_and_CSV": "PASS"}))
