"""CPU-only, separately bound report extension for the completed historical-39 CV.

No training imports, no torch, no checkpoint selection. The formal mode is gated
on completion. A synthetic fixture is clearly separated under review/ and cannot
be mistaken for actual experimental output.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
CONTRACT = ROOT / "review/figure_contract.json"
ARMS = ("box_pretrained", "geometry_pretrained")
SEEDS = (26, 42, 2026)
LABELS = {"box_pretrained": "Box-pretrained", "geometry_pretrained": "Geometry-pretrained"}
COLORS = {"box_pretrained": "#0072B2", "geometry_pretrained": "#D55E00"}
MARKERS = {26: "o", 42: "s", 2026: "^"}
SKILL = Path(r"C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\figure\scripts")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def selected(records):
    key = lambda r: hashlib.sha256(("bridge_cv_case_v1:" + r["id"]).encode()).hexdigest()
    chosen = [min((r for r in records if r["fold"] == fold), key=key) for fold in range(3)]
    chosen.append(min((r for r in records if r["id"] not in {x["id"] for x in chosen}), key=key))
    return chosen


def base_inputs(root):
    contract = read(root / "review/figure_contract.json")
    manifest = root / "data/legacy39.json"
    if sha(manifest) != contract["manifest_sha256"]:
        raise ValueError("Changed legacy manifest versus preselected figure contract")
    records = read(manifest)["records"]
    if len(records) != 39 or sum(len(r["boxes"]) for r in records) != 45:
        raise ValueError("Expected exactly 39 provided positive images and 45 boxes")
    if len({r["group_id"] for r in records}) != 28:
        raise ValueError("Expected 28 date-proxy groups")
    if [r["id"] for r in selected(records)] != contract["case_selection"]["ids"]:
        raise ValueError("Case preselection does not match the frozen outcome-independent rule")
    return contract, records


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def metric(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else None
    recall = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fn else None
    return precision, recall, f1


def validate_metric_row(row):
    if row["seed"] not in SEEDS or row["arm"] not in ARMS or row["images"] != 39 or row["gt_count"] != 45:
        raise ValueError("Unexpected pooled seed row")
    if any(type(row[k]) is not int or row[k] < 0 for k in ("tp", "fp", "fn", "gt_count")):
        raise ValueError("Count must be nonnegative integer")
    if row["tp"] + row["fn"] != 45:
        raise ValueError("Pooled GT count mismatch")
    expected = metric(row["tp"], row["fp"], row["fn"])
    for key, val in zip(("precision", "recall", "f1"), expected):
        if (val is None and row[key] is not None) or (val is not None and (not finite_number(row[key]) or abs(row[key] - val) > 1e-12)):
            raise ValueError("Pooled metric formula mismatch: " + key)


def actual_inputs(root):
    contract, originals = base_inputs(root)
    run = root / "results/legacy39_cv"
    status = read(run / "status.json")
    if status.get("state") != "complete" or status.get("completed_optimizer_updates") != 10800:
        raise RuntimeError("Formal rendering requires complete CV and all 10800 updates")
    binding_sha = sha(run / "binding.json")
    if status.get("binding_sha256") != binding_sha:
        raise ValueError("CV status binding does not match file bytes")
    summary = read(run / "summary.json")
    if summary.get("status") != "complete" or summary.get("binding_sha256") != binding_sha:
        raise ValueError("Complete summary binding is inconsistent")
    expected_artifacts = {run/f"oof_seed_{s}_{a}.json" for s in SEEDS for a in ARMS}
    expected_artifacts.update(run/n for n in ("oof_source.csv","seed_metrics.csv","fold_metrics.csv"))
    checked_artifacts=set()
    for item in summary.get("artifacts",[]):
        path=Path(item["path"])
        if path in checked_artifacts or path not in expected_artifacts or not path.is_file() or sha(path)!=item.get("sha256"):
            raise ValueError("Complete summary artifact missing, duplicate, outside expected set or changed")
        checked_artifacts.add(path)
    if checked_artifacts != expected_artifacts:
        raise ValueError("Complete summary does not cover the exact six OOF JSON and three source CSV files")
    rows = summary["seed_metrics"]
    if Counter((r["seed"], r["arm"]) for r in rows) != Counter((s, a) for s in SEEDS for a in ARMS):
        raise ValueError("Require all six seed/arm pooled metrics, no duplicates")
    for row in rows:
        validate_metric_row(row)
    oof = {}
    for seed in SEEDS:
        for arm in ARMS:
            value = read(run / f"oof_seed_{seed}_{arm}.json")
            if value["binding_sha256"] != binding_sha:
                raise ValueError("OOF binding mismatch")
            records = value["records"]
            if Counter(r["id"] for r in records) != Counter(r["id"] for r in originals):
                raise ValueError("Require exactly one OOF record per original image")
            if sum(r["gt_count"] for r in records) != 45:
                raise ValueError("OOF GT count mismatch")
            for row in records:
                original = next(r for r in originals if r["id"] == row["id"])
                if (row.get("cv_seed")!=seed or row.get("arm")!=arm or row.get("group_id")!=original["group_id"]
                        or row.get("gt_count")!=len(original["boxes"]) or row.get("width")!=original["width"]
                        or row.get("height")!=original["height"] or row["held_out_fold"] != original["fold"]
                        or row["image_sha256"] != original["sha256"]):
                    raise ValueError("OOF image or fold identity mismatch")
                if row["ground_truth_boxes_native"] != original["boxes"]:
                    raise ValueError("OOF GT coordinates changed")
                if any(type(row[k]) is not int or row[k] < 0 for k in ("tp", "fp", "fn", "gt_count")):
                    raise ValueError("Invalid native OOF counts")
                if row["tp"] + row["fn"] != row["gt_count"] or row["tp"] + row["fp"] != len(row["predictions_native"]):
                    raise ValueError("Native OOF counts inconsistent")
                for pred in row["predictions_native"]:
                    x1, y1, x2, y2, score = (pred[k] for k in ("x1", "y1", "x2", "y2", "score"))
                    if not all(finite_number(x) for x in (x1, y1, x2, y2, score)):
                        raise ValueError("Nonfinite native prediction")
                    if not (0 <= x1 < x2 <= original["width"] and 0 <= y1 < y2 <= original["height"] and 0.3 <= score <= 1):
                        raise ValueError("Out-of-range native prediction")
                oof[(seed, arm, row["id"])] = row
            pooled = {k: sum(r[k] for r in records) for k in ("tp", "fp", "fn")}
            stated = next(r for r in rows if r["seed"] == seed and r["arm"] == arm)
            if any(pooled[k] != stated[k] for k in pooled):
                raise ValueError("Native records versus summary counts disagree")
    sources = [run / n for n in ("binding.json", "status.json", "summary.json", "oof_source.csv", "seed_metrics.csv", "fold_metrics.csv")]
    sources += [run / f"oof_seed_{s}_{a}.json" for s in SEEDS for a in ARMS]
    sources += [root / "data/legacy39.json", root / "protocol_cv.json", root / "review/figure_contract.json", Path(__file__)]
    sources += [SKILL/name for name in ("setup_style.py", "export_figure.py", "visual_qa.py")]
    return contract, originals, rows, oof, sources


def setup_plotting():
    cache = ROOT / "review/.mplconfig"
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    import matplotlib
    matplotlib.use("Agg")
    sys.path.insert(0, str(SKILL))
    from setup_style import setup_style
    setup_style(journal="general", lang="en")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "axes.titlesize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "legend.fontsize": 7, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "svg.fonttype": "none",
                         "figure.constrained_layout.use": False})
    return plt


def export(fig, basename, audits):
    from export_figure import export_figure
    from visual_qa import audit_layout
    from PIL import Image
    issues = audit_layout(fig)
    audits.append({"figure": basename.name, "issues": issues})
    if any(level == "FAIL" for level, _ in issues):
        raise RuntimeError("Figure layout audit FAIL: " + str(issues))
    # Disable helper gray conversion: it silently re-crops and drops DPI metadata.
    paths = export_figure(fig, str(basename), formats=("png", "pdf", "svg"), dpi=300,
                          size_inches=tuple(fig.get_size_inches()), grayscale_preview=False, tight=False)
    with Image.open(basename.with_suffix(".png")) as image:
        gray = basename.with_name(basename.name + "_grayscale").with_suffix(".png")
        image.convert("L").save(gray, dpi=(300, 300))
    return [Path(p) for p in paths] + [gray]


def f1_figure(plt, rows, out, audits, fixture=False):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fig.subplots_adjust(left=.12, right=.91, bottom=.2, top=.84)
    offsets = {26: -.055, 42: 0, 2026: .055}
    def label_positions(arm):
        pairs = sorted((next(r["f1"] for r in rows if r["seed"] == s and r["arm"] == arm), s) for s in SEEDS)
        positions = []
        for val, seed in pairs:
            positions.append([max(.035, val, positions[-1][0]+.065 if positions else .035), seed])
        if positions[-1][0] > .965:
            excess = positions[-1][0]-.965
            positions = [[y-excess,s] for y,s in positions]
        return {s:y for y,s in positions}
    label_y = {a:label_positions(a) for a in ARMS}
    for seed in SEEDS:
        vals = [next(r["f1"] for r in rows if r["seed"] == seed and r["arm"] == a) for a in ARMS]
        x = [i + offsets[seed] for i in range(2)]
        ax.plot(x, vals, color="0.60", lw=.9, zorder=1)
        for index, arm in enumerate(ARMS):
            ax.scatter(x[index], vals[index], color=COLORS[arm], marker=MARKERS[seed], s=38,
                       edgecolor="white", linewidth=.5, zorder=3)
        # Resolve close values on separate label rails, with leaders to exact data.
        ax.annotate(f"{seed}: {vals[0]:.3f}", (x[0], vals[0]), xytext=(-.20,label_y[ARMS[0]][seed]),
                    textcoords="data", ha="right", va="center", fontsize=7,
                    arrowprops={"arrowstyle":"-","color":".6","lw":.5})
        ax.annotate(f"{seed}: {vals[1]:.3f}", (x[1], vals[1]), xytext=(1.20,label_y[ARMS[1]][seed]),
                    textcoords="data", ha="left", va="center", fontsize=7,
                    arrowprops={"arrowstyle":"-","color":".6","lw":.5})
    ax.set(xticks=(0, 1), xticklabels=[LABELS[a] for a in ARMS], xlim=(-.62, 1.62), ylim=(-.015, 1.015),
           ylabel="Pooled OOF box F1 (39 images / 45 GT boxes)")
    ax.set_yticks([i/5 for i in range(6)])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="0.9", lw=.5)
    fig.suptitle("Historical-39 internal date-group CV" + (" — SYNTHETIC FIXTURE" if fixture else ""), y=.95, fontsize=10)
    fig.text(.5, .055, "Lines pair the same fine-tuning seed; fixed source weights, not independent pretraining repeats.\n"
             "Score >= 0.3; strict IoU > 0.5; no held-out threshold or checkpoint selection.", ha="center", fontsize=7)
    paths = export(fig, out / "paired_oof_f1", audits)
    plt.close(fig)
    return paths


def diagnostic_figure(plt, rows, out, audits, fixture=False):
    import numpy as np
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.1), gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=.17, right=.98, bottom=.2, top=.81, wspace=.48)
    ordered = [next(r for r in rows if r["seed"] == s and r["arm"] == a) for s in SEEDS for a in ARMS]
    matrix = np.asarray([[r[k] for k in ("tp", "fp", "fn")] for r in ordered])
    im = axes[0].imshow(matrix, cmap="cividis", vmin=0, vmax=max(45, int(matrix.max())), aspect="auto")
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            axes[0].text(j, i, str(val), ha="center", va="center", color="white" if val < .52*im.norm.vmax else "black", fontsize=8)
    axes[0].set(xticks=(0, 1, 2), xticklabels=("TP", "FP", "FN"),
                yticks=range(6), yticklabels=[f"{r['seed']}  {'Box' if r['arm']==ARMS[0] else 'Geometry'}" for r in ordered])
    axes[0].set_title("a  Error counts", loc="left", fontweight="bold")
    cbar = fig.colorbar(im, ax=axes[0], fraction=.04, pad=.035)
    cbar.set_label("Boxes (count)", fontsize=7)
    cbar.ax.tick_params(labelsize=6)
    for r in ordered:
        if r["precision"] is None:
            continue  # Undefined precision with zero predictions is never imputed.
        axes[1].scatter(r["recall"], r["precision"], facecolor=COLORS[r["arm"]] if r["arm"]==ARMS[0] else "none",
                        marker=MARKERS[r["seed"]], s=42, edgecolor=COLORS[r["arm"]], linewidth=1.1, zorder=3)
    axes[1].set(xlim=(-.02, 1.02), ylim=(-.02, 1.02), xlabel="Recall", ylabel="Precision")
    axes[1].set_xticks([0, .25, .5, .75, 1])
    axes[1].set_yticks([0, .25, .5, .75, 1])
    axes[1].spines[["top", "right"]].set_visible(False)
    axes[1].grid(color=".9", linewidth=.5)
    axes[1].set_title("b  Fixed-threshold operating points", loc="left", fontweight="bold")
    handles = [Line2D([], [], color=COLORS[a], marker="o", linestyle="none",
                      markerfacecolor=COLORS[a] if a==ARMS[0] else "none", label=LABELS[a]) for a in ARMS]
    handles += [Line2D([], [], color=".3", marker=MARKERS[s], linestyle="none", label=f"Seed {s}") for s in SEEDS]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .075), ncol=5, frameon=False,
               columnspacing=.9, handletextpad=.25)
    fig.suptitle("Error decomposition on the same 39 positive images" + (" — FIXTURE" if fixture else ""), y=.965, fontsize=10)
    fig.text(.5, .025, "FP counts are extra boxes on positive images; this experiment does not measure deployment false alarms on negatives.",
             ha="center", fontsize=7)
    paths = export(fig, out / "count_and_pr_diagnostics", audits)
    plt.close(fig)
    return paths


def case_figure(plt, original, pair, out, index, audits, fixture=False):
    from PIL import Image
    from matplotlib.patches import Rectangle
    from matplotlib.lines import Line2D
    import matplotlib.patheffects as pe
    with Image.open(original["path"]) as handle:
        image = handle.convert("RGB")
    if image.size != (original["width"], original["height"]) or sha(original["path"]) != original["sha256"]:
        raise ValueError("Case image content/dimensions do not match frozen manifest")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0))
    fig.subplots_adjust(left=.025, right=.985, bottom=.17, top=.81, wspace=.06)
    titles = ["Provided GT", "Box-pretrained", "Geometry-pretrained"]
    for j, ax in enumerate(axes):
        ax.imshow(image, extent=(0, original["width"], original["height"], 0))
        for x1, y1, x2, y2 in original["boxes"]:
            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, edgecolor="#56B4E9", linewidth=1.1,
                                   path_effects=[pe.Stroke(linewidth=1.8, foreground="black"), pe.Normal()]))
        row = None if j == 0 else pair[ARMS[j-1]]
        if row is not None:
            for pred in row["predictions_native"]:
                ax.add_patch(Rectangle((pred["x1"], pred["y1"]), pred["x2"]-pred["x1"], pred["y2"]-pred["y1"],
                                       fill=False, edgecolor="#E69F00", linestyle=(0,(4,2)), linewidth=1.1,
                                       path_effects=[pe.Stroke(linewidth=1.8, foreground="black"), pe.Normal()]))
                # Keep score anchors inside the original native field of view.
                y = max(10, min(original["height"]-8, pred["y1"]-3))
                ax.text(pred["x1"], y, f"{pred['score']:.2f}", color="#E69F00", fontsize=6,
                        clip_on=True, path_effects=[pe.withStroke(linewidth=1.6, foreground="black")])
        extra = f"\nTP {row['tp']} / FP {row['fp']} / FN {row['fn']}" if row is not None else f"\n{len(original['boxes'])} provided box(es)"
        ax.set_title(titles[j] + extra, fontsize=8, pad=4)
        ax.set(xlim=(0, original["width"]), ylim=(original["height"], 0))
        ax.set_axis_off()
    fig.suptitle(f"Case {index}: {original['id']} | date {original['date']} | held-out fold {original['fold']} | seed 2026"
                 + (" | FIXTURE" if fixture else ""), y=.96, fontsize=8)
    handles = [Line2D([], [], color="#56B4E9", lw=1.5, label="Provided GT (solid)"),
               Line2D([], [], color="#E69F00", lw=1.5, linestyle=(0,(4,2)), label="Prediction (dashed), score >= 0.3")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.075), ncol=2, frameon=False, fontsize=7)
    fig.text(.5,.025,"Full native image; no crop or intensity adjustment. Hash-selected before complete results; illustrative, not representative.",
             ha="center", fontsize=6.7)
    paths = export(fig, out / f"case_{index:02d}_{original['id']}", audits)
    plt.close(fig)
    return paths


def profile(rows, originals):
    numeric = ("tp", "fp", "fn", "precision", "recall", "f1")
    return {"rows": len(rows), "grouping": {"arms": list(ARMS), "fine_tuning_seeds": list(SEEDS)},
            "images": 39, "provided_boxes": 45, "date_proxy_groups": 28,
            "missing_numeric_values": {k: sum(r.get(k) is None for r in rows) for k in numeric},
            "numeric_ranges": {k: {"min": min((r[k] for r in rows if r[k] is not None),default=None),
                                   "max": max((r[k] for r in rows if r[k] is not None),default=None)} for k in numeric},
            "fold_sizes": {str(f): {"images": sum(r["fold"]==f for r in originals),
                                    "boxes": sum(len(r["boxes"]) for r in originals if r["fold"]==f)} for f in range(3)},
            "interpretation": "Six rows are three paired fine-tunings, not independent pretraining/event samples; show raw points, not mean bars or p-values."}


def report_text(rows, manifest, audit, bootstrap):
    lookup = {(r["seed"],r["arm"]):r for r in rows}
    means = {a:sum(lookup[(s,a)]["f1"] for s in SEEDS)/3 for a in ARMS}
    differences = [lookup[(s,ARMS[1])]["f1"]-lookup[(s,ARMS[0])]["f1"] for s in SEEDS]
    verdict = ("几何预训练组在三次微调中均高于仅框预训练组；这仍只是历史小样本内部交叉验证证据。" if all(d>0 for d in differences)
               else "几何预训练组没有在三次微调中一致优于仅框预训练组，不能宣称几何知识已带来稳定迁移收益。")
    lines = ["# 真实极光定位桥梁：39图内部交叉验证", "", verdict, "",
             f"两组的三种子池化 F1 均值分别为 **{means[ARMS[0]]:.3f}**（仅框预训练）和 **{means[ARMS[1]]:.3f}**（几何预训练）。均值用于描述，同一预训练权重的微调种子不是独立预训练重复。", "",
             "|微调种子|组别|TP|FP|FN|Precision|Recall|F1|", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        for arm in ARMS:
            r=lookup[(seed,arm)]
            p = "未定义（无预测框）" if r["precision"] is None else f"{r['precision']:.3f}"
            lines.append(f"|{seed}|{LABELS[arm]}|{r['tp']}|{r['fp']}|{r['fn']}|{p}|{r['recall']:.3f}|{r['f1']:.3f}|")
    lines += ["", "每个种子/组别都覆盖全部39图45框，每张图只由本轮真实框微调未包含该整日期组的模型预测。按全部留出图累加 TP/FP/FN 后，使用 F1=2TP/(2TP+FP+FN)；不以三折 F1 的简单平均替代。固定 score≥0.3、NMS IoU=0.3、匹配严格 IoU>0.5，固定 final600，无阈值或权重择优。", "",
              "![三种子配对F1](../figures/cv_summary/paired_oof_f1.png)", "",
              "图1：连接线只连接同一微调种子的两组结果；纵轴保留0至1，无均值柱、无显著性星号。", "",
              "![错误分解](../figures/cv_summary/count_and_pr_diagnostics.png)", "",
              "图2：左侧为池化 TP/FP/FN 的实际框数，右侧为同一固定阈值的 precision/recall 操作点。所有图均为正图，因此 FP 仅表示正图中的多余框，不能推断真实负图或部署误报率。", "",
              "四个病例在完整结果产生前由 ID 哈希固定，每折至少一例，再补剩余最小哈希一例；均为 seed2026 的留出预测。展示原始全视野和原生坐标框，未裁剪、未调整图像亮度。它们不是成功精选图或代表性随机样本。", ""]
    for i,item in enumerate(manifest,1):
        lines += [f"![预选病例{i}](../figures/cv_summary/case_{i:02d}_{item['id']}.png)", ""]
    lines += ["本轮检验的是固定 G0A0/G1A0 在 A0 下的几何监督因素对照。两者使用同一个冻结 DINOv2 和相同真实框微调预算，不含无合成预训练或真实数据单独训练对照。因此不能据此归因整个合成训练流程的收益。", "",
              "39图及其框是历史工作流已看过的本地数据；日期只是分组代理，并非专家划定的独立物理事件。现有框不是新增专家复核标注。本结果属于内部探索，不是新事件、外部泛化或一区论文创新成立的证明。", ""]
    if audit is None:
        lines += ["独立数值审计：**待核验**。此自动生成报告不表示最终验收完成。", ""]
    else:
        lines += ["独立数值审计文件：`review/cv_result_audit.json`（具体状态以该文件为准；生成器不代替独立验收）。", ""]
    if bootstrap is None:
        lines += ["日期分组 bootstrap：待独立扩展输出；本报告不虚构区间或 p 值。", ""]
    else:
        lines += ["日期分组 bootstrap 文件：`review/bootstrap_result.json`。它条件于本轮固定源权重和三个微调种子，日期也不等同独立物理事件；不应作为外部泛化区间或物理因果证明。", ""]
    lines += ["实际逐图彩色/灰度读图与 PDF 字体检查仍须由最终验收另行记录；自动布局检查和文件哈希不代替实际读图。", ""]
    return "\n".join(lines)


def run(root):
    contract, originals, rows, oof, sources = actual_inputs(root)
    out = root / "figures/cv_summary"
    out.mkdir(parents=True, exist_ok=True)
    # Fail closed against untracked leftovers rather than silently mixing exports.
    allowed = {"paired_oof_f1", "count_and_pr_diagnostics"} | {f"case_{i:02d}_{r['id']}" for i,r in enumerate(selected(originals),1)}
    for p in out.iterdir():
        stem = p.stem.removesuffix("_grayscale")
        if p.is_file() and (stem not in allowed or p.suffix not in (".png", ".pdf", ".svg", ".csv")):
            raise RuntimeError("Unknown existing export file; preserve it and investigate: " + str(p))
    plt = setup_plotting()
    audits, outputs, case_sources = [], [], []
    write_json(root / "review/cv_figure_data_profile.json", profile(rows,originals))
    source_rows = [{k:r[k] for k in ("seed","arm","images","tp","fp","fn","gt_count","precision","recall","f1")} for r in rows]
    for name in ("paired_oof_f1", "count_and_pr_diagnostics"):
        write_csv(out / (name+".csv"), source_rows)
        outputs.append(out / (name+".csv"))
    outputs += f1_figure(plt, rows, out, audits)
    outputs += diagnostic_figure(plt, rows, out, audits)
    chosen = selected(originals)
    for i, original in enumerate(chosen,1):
        pair = {a:oof[(2026,a,original["id"])] for a in ARMS}
        outputs += case_figure(plt,original,pair,out,i,audits)
        case_rows = []
        for arm in ARMS:
            row=pair[arm]
            case_rows.append({"id": original["id"], "date":original["date"], "held_out_fold":original["fold"],
                              "seed":2026, "arm":arm,"image_path":original["path"],"image_sha256":original["sha256"],
                              "width":original["width"],"height":original["height"],
                              "gt_boxes_native":json.dumps(original["boxes"],separators=(",",":")),
                              "predictions_native":json.dumps(row["predictions_native"],separators=(",",":")),
                              "tp":row["tp"],"fp":row["fp"],"fn":row["fn"],"final_sha256":row["final_sha256"]})
        path = out / f"case_{i:02d}_{original['id']}.csv"
        write_csv(path,case_rows)
        outputs.append(path)
        case_sources.append({"id":original["id"],"date":original["date"],"fold":original["fold"],"sha256":original["sha256"]})
        sources.append(Path(original["path"]))
    audit_path = root / "review/cv_result_audit.json"
    boot_path = root / "review/bootstrap_result.json"
    audit = read(audit_path) if audit_path.is_file() else None
    bootstrap = read(boot_path) if boot_path.is_file() else None
    sources += [p for p in (audit_path,boot_path) if p.is_file()]
    report = root / "reports/39图交叉验证结果报告.md"
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(report_text(rows,case_sources,audit,bootstrap),encoding="utf-8")
    outputs.append(report)
    write_json(root / "review/cv_figure_layout_audit.json",{"status":"programmatic_checks_only", "figures":audits,
               "actual_visual_review":"PENDING; root must inspect all six color and six grayscale views", "case_selection":case_sources})
    outputs += [root / "review/cv_figure_layout_audit.json",root / "review/cv_figure_data_profile.json"]
    manifest = {"status":"rendered_pending_actual_visual_review_and_font_audit", "created_utc":datetime.now(timezone.utc).isoformat(),
                "script_sha256":sha(Path(__file__)),"contract_sha256":sha(CONTRACT),
                "sources":[{"path":str(p.resolve()),"sha256":sha(p)} for p in sources],
                "outputs":[{"path":str(p.resolve()),"sha256":sha(p),"bytes":p.stat().st_size} for p in outputs],
                "logical_figures":6,"color_gray_views":12,"case_selection":case_sources,
                "pdf_fonttype_requested":42,"svg_text_editable_requested":True,
                "actual_pdf_fonts_verified":False,"actual_visual_review_complete":False}
    write_json(root / "review/cv_figure_manifest.json",manifest)
    return {"status":manifest["status"],"logical_figures":6,"outputs":len(outputs),"manifest":str(root/"review/cv_figure_manifest.json")}


def check_inputs(root):
    contract, originals = base_inputs(root)
    status_path = root / "results/legacy39_cv/status.json"
    status = read(status_path) if status_path.is_file() else {}
    ready = status.get("state") == "complete" and status.get("completed_optimizer_updates") == 10800
    if ready:
        actual_inputs(root)
    return {"status":"PASS", "formal_render_ready":ready,"cv_state":status.get("state"),
            "completed_updates":status.get("completed_optimizer_updates"),"training_launched":False,"gpu_used":False,
            "manifest_verified":True,"preselected_case_ids":[r["id"] for r in selected(originals)],
            "contract_sha256":sha(root/"review/figure_contract.json")}


def fixture(root):
    """Toy numeric/layout check only; no real image/weight inference or formal output."""
    import numpy as np
    from PIL import Image
    out = root / "review/figure_fixture_only"
    out.mkdir(parents=True,exist_ok=True)
    rows=[]
    counts=[(18,11,27),(16,13,29),(20,8,25),(19,10,26),(15,12,30),(22,9,23)]
    for (seed,arm),(tp,fp,fn) in zip(((s,a) for s in SEEDS for a in ARMS),counts):
        p,r,f=metric(tp,fp,fn)
        rows.append(dict(seed=seed,arm=arm,images=39,gt_count=45,tp=tp,fp=fp,fn=fn,precision=p,recall=r,f1=f))
    for row in rows:
        validate_metric_row(row)
    validate_metric_row(dict(seed=26,arm=ARMS[0],images=39,gt_count=45,tp=0,fp=0,fn=45,
                             precision=None,recall=0.0,f1=0.0))
    try:
        validate_metric_row({**rows[0],"f1":float("nan")})
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite metric was not rejected")
    plt=setup_plotting()
    audits=[]
    paths=f1_figure(plt,rows,out,audits,fixture=True)+diagnostic_figure(plt,rows,out,audits,fixture=True)
    # Synthetic native-coordinate fixture exercises GT/prediction frame and text placement.
    picture=np.zeros((440,440,3),dtype=np.uint8)
    picture[:,:,0]=np.arange(440,dtype=np.uint8)[None,:]//3
    picture[:,:,1]=np.arange(440,dtype=np.uint8)[:,None]//2
    image_path=out/"SYNTHETIC_FIXTURE_IMAGE.png"
    Image.fromarray(picture).save(image_path)
    original=dict(id="SYNTHETIC_FIXTURE",date="NOT_REAL",fold=0,path=str(image_path),sha256=sha(image_path),
                  width=440,height=440,boxes=[[100,150,200,250]])
    pair={a:dict(predictions_native=[dict(x1=105,y1=155,x2=205,y2=255,score=.87)],tp=1,fp=0,fn=0) for a in ARMS}
    paths+=case_figure(plt,original,pair,out,1,audits,fixture=True)
    result={"status":"PASS","data":"synthetic fixture only; not experiment results","gpu_used":False,
            "training_launched":False,"checks":["six-row schema","exact pooled metric formula","nonfinite rejection","numeric and native-coordinate image layout"],
            "layout_audits":audits,"outputs":[{"path":str(p),"sha256":sha(p)} for p in paths],
            "visual_review":"PENDING actual fixture image inspection; never a formal result acceptance"}
    write_json(root/"review/cv_figure_fixture_check.json",result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-inputs",action="store_true")
    group.add_argument("--check-fixture",action="store_true")
    group.add_argument("--run",action="store_true")
    args=parser.parse_args()
    result=run(ROOT) if args.run else fixture(ROOT) if args.check_fixture else check_inputs(ROOT)
    print(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
