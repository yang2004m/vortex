"""Produce the paired evaluation report from a completed full run."""

import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent / "code"))
from aurora_qwen.five_view_experiment import partition_metrics, select_threshold
from aurora_qwen.storage import json_read, jsonl_read

WITHIN = "within_capture_s42"
GLOBAL = "global_image_s43"
GROUPS = {WITHIN: "时刻内随机", GLOBAL: "图片全局随机"}


def dino_scores(rows):
    return [{**row, "logit": row["candidate"]["score"] if row["candidate"] else -1.0} for row in rows]


def classification_scores(rows):
    """Reuse the validation sweep with frame labels as the success criterion."""
    return [{**row, "candidate": True, "iou": float(row["label"])} for row in rows]


def auc(rows):
    positive = np.array([row["logit"] for row in rows if row["label"]])
    negative = np.array([row["logit"] for row in rows if not row["label"]])
    pairs = positive[:, None] - negative
    return float(((pairs > 0).sum() + 0.5 * (pairs == 0).sum()) / pairs.size)


def proportions(metrics):
    columns = (("gate_tp", "positive"), ("gate_fp", "negative"),
               ("true_box", "positive"), ("negative_with_box", "negative"))
    return " | ".join(f"{metrics[a]}/{metrics[b]}（{metrics[a] / metrics[b]:.2%}）" for a, b in columns)


def indicators(row):
    gate = row["gate_positive"]
    displayed = bool(row["boxes"])
    return np.array([gate, displayed and row["iou"] >= 0.50] if row["label"] else
                    [gate, displayed], dtype=np.int64)


def paired_interval(first, second, label, draws=5000):
    blocks = defaultdict(list)
    for key, row in first.items():
        if row["label"] == label:
            blocks[row["date"]].append(indicators(second[key]) - indicators(row))
    changes = np.stack([np.stack(values).sum(axis=0) for values in blocks.values()])
    sizes = np.array([len(values) for values in blocks.values()])
    rng = np.random.default_rng(42)
    sample = rng.integers(0, len(sizes), size=(draws, len(sizes)))
    estimates = changes[sample].sum(axis=1) / sizes[sample].sum(axis=1, keepdims=True)
    delta = changes.sum(axis=0) / sizes.sum()
    lows, highs = np.percentile(estimates, [2.5, 97.5], axis=0)
    return zip(delta, lows, highs, strict=True)


def build_report(folder):
    metrics = json_read(folder / "metrics.json")
    audit = json_read(folder / "split_audit.json")
    if audit.get("pilot_per_cell"):
        raise ValueError("This report requires a full run.")
    validation = {name: list(jsonl_read(folder / name / "val.jsonl")) for name in GROUPS}
    tests = {name: {r["id"]: r for r in jsonl_read(folder / name / "test.jsonl")} for name in GROUPS}
    common_ids = sorted(set(tests[WITHIN]) & set(tests[GLOBAL]))
    common = {name: {key: tests[name][key] for key in common_ids} for name in GROUPS}
    for key, left in common[WITHIN].items():
        right = common[GLOBAL][key]
        if any(left[field] != right[field] for field in ("label", "date", "candidate", "iou")):
            raise ValueError(f"The two tests disagree on a controlled input: {key}")
    if len(common_ids) != audit["common_frames"]:
        raise ValueError("Common test count disagrees with the split audit.")

    lines = [
        "# 五视图与整图二分类头的划分对照结果", "",
        "本轮使用原生 BF16 冻结 Qwen Instruct 底模，只拟合两个帧级二分类头。定位由同一冻结 "
        "DINO 底模按五视图全局最高分完成。", "",
        f"共同测试 {len(common_ids)} 张，其中阳性 {audit['common_positive']} 张。"
        f"两组各自在验证集选阈值，验证负帧出框预算为 {metrics['negative_budget']:.0%}。"
        "正确出框要求最终框与任一人工真框的 IoU ≥ 0.50。", "",
        "## 分类和最终出框", "",
        "| 测试范围 | 组别 | 分类召回率 | 负帧误放行率 | 阳性正确出框率 | 负帧误出框率 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for scope, name in ((f"共同 {len(common_ids)} 张", "common_test"), ("各自完整清单", "test"), ("验证", "val")):
        for group, desc in GROUPS.items():
            lines.append(f"| {scope} | {desc} | {proportions(metrics['results'][group][name])} |")
    lines.extend([
        "", "下表以图片全局随机减时刻内随机计算差值。"
        "按观测日期分组，对同一批配对结果重抽样 5,000 次。", "",
        "| 指标 | 差值（百分点） | 配对 95% 区间（百分点） |",
        "|---|---:|---:|",
    ])
    for label, names in ((1, ("分类召回率", "阳性正确出框率")), (0, ("负帧误放行率", "负帧误出框率"))):
        differences = paired_interval(common[WITHIN], common[GLOBAL], label)
        for name, (estimate, low, high) in zip(names, differences, strict=True):
            lines.append(f"| {name} | {100 * estimate:+.2f} | [{100 * low:+.2f}, {100 * high:+.2f}] |")

    lines.extend([
        "", "## 共同测试的定位诊断", "",
        "| 组别 | 阳性被门控拒绝 | 放行但无候选 | 放行但框偏离 | 阳性正确框 |",
        "|---|---:|---:|---:|---:|",
    ])
    for group, desc in GROUPS.items():
        row = metrics["results"][group]["common_test"]
        lines.append(f"| {desc} | {row['positive_rejected']} | {row['positive_without_candidate']} | "
                     f"{row['positive_with_wrong_box']} | {row['true_box']} |")
    possible = sum(row["label"] and row["iou"] >= 0.5 for row in common[WITHIN].values())
    if not possible:
        lines.extend([
            "", "共同测试的定位正确数为零，检验受当前定位后端限制。两套联合阈值均选择了全拒绝工作点，"
            "主表中的零误报对应零放行。配对区间也随当前输出退化为零，"
            "因此无法凭该区间判断两种划分的分类能力是否等效。",
        ])
    lines.extend([
        "", f"同一 DINO 对所有共同测试帧无条件保留最高分框时，有 **{possible}/{audit['common_positive']}**"
        " 张阳性的最高框位置正确。整帧门控决定哪些框最终展示，框的位置由定位器决定。", "",
        "以下对照使用同一候选，按 DINO 分数决定是否出框。DINO 阈值在各组对应的验证集按同一预算确定。", "",
        "| 阈值所用划分 | 共同测试阳性正确出框 | 共同测试负帧误出框 |",
        "|---|---:|---:|",
    ])
    for group, desc in GROUPS.items():
        threshold = select_threshold(dino_scores(validation[group]), metrics["negative_budget"])
        stat = partition_metrics(dino_scores(list(common[group].values())), threshold)
        lines.append(f"| {desc} | {stat['true_box']}/{stat['positive']} | "
                     f"{stat['negative_with_box']}/{stat['negative']} |")
    lines.extend([
        "", "## 单独检查分类头", "",
        "此诊断在验证集限制负帧误放行率，并以帧级召回选阈值。它使用已训练的同一分类头，"
        "阈值与主实验的联合出框目标分开。AUC 按共同测试原始 logit 计算。", "",
        "| 组别 | 共同测试 ROC AUC | 阳性放行 | 阴性放行 | 放行且位置正确 |",
        "|---|---:|---:|---:|---:|",
    ])
    for group, desc in GROUPS.items():
        threshold = select_threshold(classification_scores(validation[group]), metrics["negative_budget"])
        rows = list(common[group].values())
        stat = partition_metrics(rows, threshold)
        lines.append(f"| {desc} | {auc(rows):.4f} | {stat['gate_tp']}/{stat['positive']} | "
                     f"{stat['gate_fp']}/{stat['negative']} | {stat['true_box']}/{stat['positive']} |")
    lines.extend([
        "", "| 测试范围 | DINO 无条件最高框命中阳性帧 | 阳性最高框的中位 IoU |",
        "|---|---:|---:|",
    ])
    for scope, rows in (("共同测试", common[WITHIN].values()),
                        ("时刻内随机完整测试", tests[WITHIN].values()),
                        ("图片全局随机完整测试", tests[GLOBAL].values())):
        overlaps = np.array([row["iou"] for row in rows if row["label"]])
        lines.append(f"| {scope} | {(overlaps >= 0.5).sum()}/{len(overlaps)} | {np.median(overlaps):.4f} |")
    lines.extend(["", "## 同源处理版本", ""])
    for group, desc in GROUPS.items():
        count = audit["assignments"][group]["common_test_with_train_capture"]
        lines.append(f"- {desc}的共同测试中有 {count}/{len(common_ids)} 张在训练中有同一时刻的其他版本。")
    lines.append("- 本轮衡量两种历史图片划分下的表现。未见观测日期的泛化需要另取隔离日期评估。")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    args.report.write_text(build_report(args.results), encoding="utf-8")
