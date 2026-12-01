"""实验图。流程：原始训练日志与开发对照 → 样本加权汇总 → 折线图与诊断图。"""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")

from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from PIL import Image

RUN = Path(__file__).resolve().parent
FIGURES = RUN / "figures"
STAGES = (
    ("instruct_8e", "Instruct 4B QLoRA", "监督损失"),
    ("projection_12e", "冻结 Embedding 的残差投影", "投影训练损失"),
    ("embedding_8e", "Embedding 2B LoRA", "对比损失"),
)
BLUE = "#006591"
ORANGE = "#BF5B13"
GRAY = "#8794A1"
INK = "#18283A"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def training_data(directory):
    """按同一轮的样本数加权，检查原日志连续、有限且与检查点一致。"""
    rows = read_rows(directory / "loss.jsonl")
    checkpoint = read_json(directory / "checkpoint.json")
    if len(rows) != checkpoint["steps"] or not rows:
        raise ValueError(f"{directory.name} 的训练日志行数与检查点步数不符")
    groups = defaultdict(list)
    for step, row in enumerate(rows, 1):
        if row["step"] != step or row["samples"] <= 0 or not math.isfinite(row["loss"]):
            raise ValueError(f"{directory.name} 的第 {step} 步记录无效")
        groups[row["epoch"]].append(row)
    if list(groups) != list(range(1, len(groups) + 1)):
        raise ValueError(f"{directory.name} 的轮号不连续")
    epochs = []
    scattered = []
    for epoch, group in groups.items():
        sample_count = sum(row["samples"] for row in group)
        mean_loss = sum(row["loss"] * row["samples"] for row in group) / sample_count
        epochs.append({"epoch": epoch, "optimizer_steps": len(group), "sample_count": sample_count,
                       "mean_loss": mean_loss})
        seen = 0
        for row in group:
            seen += row["samples"]
            scattered.append((epoch - 1 + seen / sample_count, row["loss"]))
    return epochs, scattered


def set_style():
    for candidate in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        try:
            font_manager.findfont(candidate, fallback_to_default=False)
        except ValueError:
            continue
        break
    else:
        raise RuntimeError("需要可用的中文字体，例如 Microsoft YaHei。")
    plt.rcParams.update({
        "font.family": [candidate, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#B3BCC6",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9.5,
        "axes.titlesize": 12,
        "xtick.color": INK,
        "ytick.color": INK,
        "grid.color": "#DCE2E8",
        "grid.linewidth": 0.6,
    })


def plot_loss(run=RUN, figures=FIGURES, stages=STAGES):
    """同类统计用相同标记。不同目标的损失各有独立纵轴。"""
    figure, axes = plt.subplots(1, 3, figsize=(10.8, 3.95))
    figure.subplots_adjust(left=0.076, right=0.978, top=0.77, bottom=0.16, wspace=0.45)
    figure.text(0.076, 0.925, "实图开发训练损失", fontsize=17, weight="bold")
    table = []
    for panel, (axis, (key, title, loss_label)) in enumerate(zip(axes, stages, strict=True)):
        epochs, scattered = training_data(run / key)
        table.extend({"stage": key, **row} for row in epochs)
        xs, ys = zip(*scattered)
        axis.scatter(xs, ys, s=8 if len(scattered) >= 100 else 11, color=GRAY,
                     alpha=0.48 if len(scattered) >= 100 else 0.7, edgecolors="none", zorder=2)
        axis.plot([row["epoch"] for row in epochs], [row["mean_loss"] for row in epochs],
                  color=BLUE, marker="o", markersize=3.8, linewidth=1.8, zorder=3)
        axis.set_title(f"{chr(97 + panel)}   {title}", loc="left", pad=11)
        axis.set_xlabel("训练轮次")
        axis.set_ylabel(loss_label)
        axis.grid(axis="y")
        axis.set_xlim(0, len(epochs) + 0.42)
        if key.startswith("projection_") and min(ys) > 0:
            axis.set_yscale("log")
            axis.set_ylim(min(ys) * 0.74, max(ys) * 1.45)
            axis.set_ylabel("投影训练损失（对数轴）")
        else:
            axis.set_ylim(0, max(ys) * 1.10)
        count = len(epochs)
        interval = max(1, count // 4)
        axis.set_xticks(sorted({1, count, *range(interval, count, interval)}))
        axis.text(0.98, 0.95, f"{len(scattered)} 个优化步", transform=axis.transAxes,
                  ha="right", va="top", color="#526579", fontsize=8)
    figure.legend(handles=[
        Line2D([], [], linestyle="none", marker="o", markersize=4, color=GRAY, label="逐步损失"),
        Line2D([], [], color=BLUE, marker="o", markersize=4, label="按样本数加权的轮均值"),
    ], loc="upper right", bbox_to_anchor=(0.979, 0.958), frameon=False, ncol=2,
                  handletextpad=0.5, columnspacing=1.0, fontsize=8.6)
    with (figures / "epoch_loss.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return figure


def add_box(axis, box, color, linestyle):
    x0, y0, x1, y1 = box
    axis.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=color,
                             linestyle=linestyle, linewidth=1.6))


def plot_diagnostics():
    """显示原图上的坐标差异和单张查询的全部五个检索分数。"""
    source = RUN / "development_comparison"
    retrieval = read_json(source / "image_retrieval.json")
    diagnostic = read_json(source / "malformed_location_diagnostic.json")["cases"][0]
    query = next(row for row in read_rows(RUN / "development_reviews.jsonl")
                 if row["frame_id"] == retrieval["query"])
    figure, (overlay, scores) = plt.subplots(1, 2, figsize=(8.8, 4.95),
                                             gridspec_kw={"width_ratios": [1, 1.35]})
    figure.subplots_adjust(left=0.067, right=0.962, top=0.77, bottom=0.16, wspace=0.53)
    figure.text(0.067, 0.94, "开发样本输出诊断", fontsize=17, weight="bold")
    overlay.set_title("a   原图坐标叠加", loc="left", pad=10)
    with Image.open(query["image"]) as image:
        overlay.imshow(image.convert("L"), cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                       extent=(0, image.width, image.height, 0))
    add_box(overlay, diagnostic["target_box"], "#56B4E9", "-")
    add_box(overlay, diagnostic["extracted_box"], "#E69F00", "--")
    overlay.set_axis_off()
    overlay.set_anchor("N")
    overlay.legend(handles=[
        Line2D([], [], color="#0072B2", label="人工框"),
        Line2D([], [], color=ORANGE, linestyle="--", label="从无效 JSON 提取的坐标"),
    ], loc="upper left", bbox_to_anchor=(-0.01, -0.02), frameon=False, fontsize=8.8,
        handletextpad=0.5)
    overlay.text(0.02, 0.035, f"离线 IoU  {diagnostic['iou']:.3f}", transform=overlay.transAxes,
                 ha="left", va="bottom", color="white", fontsize=8.8,
                 bbox={"facecolor": "#172333", "edgecolor": "none", "pad": 3})
    scores.set_title("b   同一回卷查询的图搜图得分", loc="left", pad=10)
    for y, key in enumerate(("base", "projection", "lora")):
        ranked = retrieval["variants"][key]["ranked"]
        for role, color, marker in (("supports_vortex", BLUE, "o"), ("other_shape", ORANGE, "x")):
            points = [row for row in ranked if row["class"] == role]
            for index, point in enumerate(points):
                offset = (index - (len(points) - 1) / 2) * 0.14
                scores.scatter(point["score"], y + offset, marker=marker, color=color, s=29, zorder=3)
    scores.set_yticks([0, 1, 2], ["原始向量", "残差投影", "对比 LoRA"])
    scores.set_ylim(2.52, -0.52)
    scores.set_xlim(-0.09, 1.045)
    scores.set_xlabel("余弦相似度")
    scores.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    scores.grid(axis="x")
    scores.legend(handles=[
        Line2D([], [], marker="o", color=BLUE, linestyle="none", label="回卷例"),
        Line2D([], [], marker="x", color=ORANGE, linestyle="none", label="折返例"),
    ], loc="upper right", bbox_to_anchor=(1.0, 1.19), ncol=2, frameon=False, fontsize=8.8)
    return figure


def save_figure(figure, base, audit=None, figures=FIGURES):
    if audit:
        problems = audit(figure)
        for problem in problems:
            print(base, problem)
    figure.savefig(figures / f"{base}.png", dpi=300)
    figure.savefig(figures / f"{base}.svg")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-tools", type=Path, help="可选科研可视化工具脚本目录")
    parser.add_argument("--training-run", type=Path, help="为另一轮实图训练导出损失图")
    parser.add_argument("--stage-dirs", nargs=3, default=("instruct_24e", "projection_36e", "embedding_24e"),
                        metavar=("INSTRUCT", "PROJECTION", "EMBEDDING"), help="训练目录中三个阶段的子目录名")
    args = parser.parse_args()
    audit = None
    if args.audit_tools:
        sys.path.insert(0, str(args.audit_tools))
        from visual_qa import audit_layout
        audit = audit_layout
    set_style()
    if args.training_run:
        run = args.training_run.absolute()
        figures = run / "figures"
        figures.mkdir(exist_ok=True)
        stages = tuple((key, title, label) for key, (_, title, label) in zip(args.stage_dirs, STAGES, strict=True))
        save_figure(plot_loss(run, figures, stages), "training_loss", audit, figures)
        return
    FIGURES.mkdir(exist_ok=True)
    save_figure(plot_loss(), "training_loss", audit)
    save_figure(plot_diagnostics(), "development_diagnostics", audit)


if __name__ == "__main__":
    main()
