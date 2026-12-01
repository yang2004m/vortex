"""Render the Qwen auroral-vortex training and inference architecture."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.path import Path as MplPath


ROOT = Path(__file__).resolve().parent
W, H = 1480, 1030
INK, MUTED, LINE = "#152737", "#435767", "#768894"
STROKE, PAPER, PALE = "#c3ced5", "#ffffff", "#f5f8fa"
BLUE, BLUE_BG = "#20577d", "#edf5fa"
TEAL, TEAL_BG = "#205e55", "#ecf6f2"
FONT = "Microsoft YaHei"

plt.rcParams.update({"font.family": FONT, "svg.fonttype": "none", "text.parse_math": False})
fig = plt.figure(figsize=(14.8, 10.3), facecolor=PAPER)
ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
ax.set_axis_off()


def label(x, y, value, size=12, color=INK, bold=False):
    props = FontProperties(family=FONT, size=size, weight="bold" if bold else "normal")
    ax.text(x, y, value, fontproperties=props, ha="left", va="center", color=color, zorder=4)


def panel(y, height, title, note):
    ax.add_patch(FancyBboxPatch((36, y), 1408, height, boxstyle="round,pad=0,rounding_size=11",
                                edgecolor=STROKE, facecolor=PALE, lw=0.8, zorder=0))
    label(60, y + 30, title, 16, bold=True)
    label(202, y + 30, note, 10.5, MUTED)


def node(x, y, w, h, title, lines, *, accent=None, rounded=False):
    edge, fill = accent if accent is not None else (STROKE, PAPER)
    if rounded:
        shape = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=9")
    else:
        shape = Rectangle((x, y), w, h)
    shape.set(facecolor=fill, edgecolor=edge, linewidth=1, zorder=2)
    ax.add_patch(shape)
    label(x + 15, y + 24, title, 13, edge if accent else INK, bold=True)
    for index, line in enumerate(lines):
        label(x + 15, y + 50 + index * 21, line, 10.2, MUTED)


def route(*points, dashed=False, color=LINE):
    path = MplPath(points, [MplPath.MOVETO, *([MplPath.LINETO] * (len(points) - 1))])
    ax.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=12,
                                 color=color, lw=1.25, linestyle="--" if dashed else "-", zorder=1))


label(42, 49, "基于 Qwen 的极光涡旋检测与复核", 28, bold=True)
label(43, 86, "按图片随机划分 · Qwen 双 LoRA 训练 · 冻结 Grounding DINO", 12, MUTED)

panel(119, 282, "离线训练", "两种训练任务使用同一训练集")
node(60, 209, 223, 108, "原图与人工标注", ["5,475 张极光图", "框坐标、类别、逐图说明"], rounded=True)
node(326, 209, 254, 108, "按图片全局随机划分", ["训练 3,039 · 验证 1,218", "测试 1,218 · 种子 43"])
node(659, 168, 303, 96, "Embedding 三元组", ["查询图 + 正例 + 反例", "图搜图、图搜文 · 3,316 条/轮"])
node(659, 281, 303, 96, "Instruct 监督样本", ["图块定位 6,126 条/轮", "候选复核 3,081 条/轮"])
node(1030, 168, 388, 96, "Qwen3-VL Embedding LoRA", ["对比学习，拉大正反例相似度差", "BF16 · 每步 8 条 · 2 轮"], accent=(BLUE, BLUE_BG))
node(1030, 281, 388, 96, "Qwen3-VL Instruct LoRA", ["监督生成，学习输出框与复核判定", "BF16 · 每步 8 条 · 2 轮"], accent=(TEAL, TEAL_BG))
route((283, 263), (326, 263))
route((580, 263), (620, 263), (620, 216), (659, 216))
route((580, 263), (620, 263), (620, 329), (659, 329))
route((962, 216), (1030, 216))
route((962, 329), (1030, 329))

panel(425, 356, "整帧推理", "Qwen 复核固定候选，动态参考可作对照")
node(60, 493, 217, 115, "输入极光整帧", ["重叠多尺度切块", "几何选窗或检索辅助选窗"], rounded=True)
node(315, 493, 266, 115, "产生定位候选", ["冻结 Grounding DINO", "可选 Instruct 框与定位短语"])
node(620, 493, 222, 115, "合并与排序", ["坐标映射、IoU 去重", "保留 Top-K 候选"])
node(880, 493, 248, 115, "Instruct LoRA 复核", ["候选紧裁 + 上下文宽裁", "输出判定、证据、参考编号"], accent=(TEAL, TEAL_BG))
node(1167, 493, 251, 115, "输出涡旋检测框", ["保留支持涡旋的候选", "整帧标记与逐框复核记录"], rounded=True)
route((277, 550), (315, 550))
route((581, 550), (620, 550))
route((842, 550), (880, 550))
route((1128, 550), (1167, 550))
node(400, 660, 257, 93, "参考图库", ["训练集图卡与文本判据", "排除同日期的图像参考"])
node(723, 660, 333, 93, "Embedding LoRA 动态检索", ["按形态相似度选正反例参考", "可在图块和候选框阶段启用"], accent=(BLUE, BLUE_BG))
route((657, 706), (723, 706), dashed=True, color=BLUE)
route((1004, 660), (1004, 608), dashed=True, color=BLUE)
label(1067, 705, "虚线为可选参考支路", 10.2, MUTED)

panel(805, 195, "评估口径", "在固定验证集或测试集上比较模型与数据划分")
node(60, 869, 428, 102, "Embedding 检索", ["图搜图 / 图搜文", "成对排序准确率与相似度差"], accent=(BLUE, BLUE_BG))
node(524, 869, 429, 102, "Instruct 候选框复核", ["固定人工候选或固定 DINO 候选", "复核准确率、漏判与误判"], accent=(TEAL, TEAL_BG))
node(990, 869, 428, 102, "整帧检测", ["候选 Recall@K · AP50", "整帧召回率与每帧误报"])

for suffix in ("svg", "png"):
    fig.savefig(ROOT / f"flow_overall_model.{suffix}", dpi=300, facecolor=PAPER)
plt.close(fig)
