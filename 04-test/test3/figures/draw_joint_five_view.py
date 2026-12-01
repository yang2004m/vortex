"""Render the current five-epoch training and offline inference architecture."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image


HERE = Path(__file__).resolve().parent
SAMPLE = HERE.parent / "data_last/images/h_N20040202G195312_ccc124b3723d/original.jpg"
for filename in ("msyh.ttc", "msyhbd.ttc"):
    font_manager.fontManager.addfont(f"C:/Windows/Fonts/{filename}")
plt.rcParams.update({"font.family": "Microsoft YaHei", "svg.fonttype": "none"})

WIDTH = 1800
BG, WHITE = "#f6f8fa", "#ffffff"
INK, MUTED, BORDER, ARROW = "#172832", "#425664", "#d4dce1", "#60717c"
TEAL, TEAL_BG = "#226a63", "#edf6f4"
BLUE, BLUE_BG = "#234f7b", "#edf3fa"
PURPLE, PURPLE_BG = "#654779", "#f3eff7"


class Diagram:
    def __init__(self, height, title, subtitle):
        self.fig = plt.figure(figsize=(15, height / 120), facecolor=BG)
        self.ax = self.fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(height, 0))
        self.ax.axis("off")
        self.text(60, 40, title, size=34, bold=True)
        self.text(62, 107, subtitle, size=14.5, color=MUTED)

    def text(self, x, y, value, *, size=15, bold=False, color=INK, center=False):
        self.ax.text(x, y, value, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                     ha="center" if center else "left", va="top", zorder=5)

    def rectangle(self, x, y, w, h, *, fill=WHITE, edge=BORDER, radius=8):
        self.ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                        fc=fill, ec=edge, lw=1, zorder=2))

    def card(self, x, y, w, h, heading, lines, *, theme=(INK, WHITE), reasons=()):
        color, fill = theme
        self.rectangle(x, y, w, h, fill=fill, radius=7)
        self.text(x + 20, y + 14, heading, size=16.2, bold=True, color=color)
        body_top = 51
        if reasons:
            self.text(x + 20, y + 55, "为什么微调", size=12.5, bold=True, color=color)
            for index, reason in enumerate(reasons):
                self.text(x + 20, y + 83 + index * 26, reason, size=12.3, color=INK)
            body_top = 184
            self.ax.plot([x + 20, x + w - 20], [y + 168, y + 168], lw=0.8, color=BORDER, zorder=3)
        for index, line in enumerate(lines):
            self.text(x + 20, y + body_top + index * 26, line, size=12.5, color=MUTED)

    def arrow(self, *points, color=ARROW):
        if len(points) > 2:
            self.ax.plot(*zip(*points[:-1]), lw=1.45, color=color, zorder=3)
        self.ax.add_patch(FancyArrowPatch(points[-2], points[-1], arrowstyle="-|>", color=color,
                                         mutation_scale=13, lw=1.45, shrinkA=0, shrinkB=1, zorder=4))

    def diamond(self, x, y, w, h, title, condition):
        self.ax.add_patch(Polygon([(x, y - h/2), (x + w/2, y), (x, y + h/2), (x - w/2, y)],
                                  closed=True, fc=WHITE, ec=BLUE, lw=1.2, zorder=2))
        self.text(x, y - 25, title, size=14.2, bold=True, color=BLUE, center=True)
        self.text(x, y + 4, condition, size=12, color=MUTED, center=True)

    def footer(self, y, heading, line):
        self.ax.plot([60, 1740], [y, y], lw=0.8, color=BORDER, zorder=2)
        self.text(60, y + 17, heading, size=12, bold=True)
        self.text(60, y + 46, line, size=11.7, color=MUTED)

    def save(self, stem):
        self.fig.savefig(HERE / f"{stem}.png", dpi=300)
        self.fig.savefig(HERE / f"{stem}.svg")
        plt.close(self.fig)


def training():
    d = Diagram(1463, "极光涡旋识别与定位｜训练架构",
                "两种历史图片划分各自训练 5 个 epoch，使用相同底模与种子。下图展开其中一组的一轮。")
    d.card(60, 157, 810, 113, "A · 同一观测时刻内随机分版本",
           ["同一时刻各留一个版本进入验证和测试，其余进入训练。",
            "训练 3,038 帧　｜　验证 1,218 帧　｜　测试 1,218 帧"])
    d.card(930, 157, 810, 113, "B · 图片全局随机",
           ["在整个图像集合中打乱处理版本。",
            "训练 3,039 帧　｜　验证 1,217 帧　｜　测试 1,218 帧"])
    d.arrow((465, 270), (465, 292), (760, 292), (760, 316))
    d.arrow((1335, 270), (1335, 292), (1040, 292), (1040, 316))
    d.rectangle(60, 317, 1680, 69, fill="#e9edf1")
    d.text(900, 333, "各组仅使用自己的训练分区更新参数与建立参考库",
           size=17, bold=True, center=True)
    for center in (320, 900, 1480):
        d.arrow((center, 386), (center, 427))

    teal, blue, purple = (TEAL, TEAL_BG), (BLUE, BLUE_BG), (PURPLE, PURPLE_BG)
    d.card(60, 427, 520, 274, "① Qwen Embedding 2B", [
        "输入　不同拍摄时刻的查询、正例、反例裁图",
        "图搜图对比损失更新 rank-4 LoRA",
        "输出　当轮 Embedding 适配权重",
    ], theme=teal, reasons=[
        "通用相似度容易受亮度、背景等外观影响。",
        "用形似反例训练，让检索更关注局部回卷，",
        "区分非涡旋的普通折返和相邻弧带。",
    ])
    d.card(640, 427, 520, 274, "③ Qwen Instruct 4B", [
        "输入　完整原图及固定形态提示",
        "读取最后提示位置，进行层归一化",
        "输出　2,560 维整图隐藏向量",
    ], theme=blue, reasons=[
        "原流程逐框复核，缺少统一的整帧判决。",
        "用人工帧级标签适配整图表示，让分类头",
        "判断有无可见涡旋，控制整帧是否出框。",
    ])
    d.card(1220, 427, 520, 274, "④ Grounding DINO", [
        "输入　原图、人工真框与固定英文短语",
        "每个原图每轮选 1 个视图，逐轮轮换",
        "切过真框时回退整图，阴性帧也参与训练",
    ], theme=purple, reasons=[
        "上一轮共同测试的 DINO 底模最高分框",
        "命中 0/114 张阳性原图（IoU ≥ 0.50）。",
        "用人工真框训练回卷亮弧的位置与尺度。",
    ])
    d.arrow((320, 701), (320, 742), color=TEAL)
    d.arrow((900, 701), (900, 742), color=BLUE)
    d.arrow((1480, 701), (1480, 742), color=PURPLE)
    d.card(60, 742, 520, 167, "② 五视图检索", [
        "用当轮 Embedding 重新编码视图与训练库",
        "整图和局部分库，排除同一拍摄时刻",
        "每个视图取最相似正例、最相似负例",
        "输出　每帧 10 个余弦相似度",
    ], theme=teal)
    d.card(640, 742, 520, 167, "整图二分类头", [
        "拼接 2,560 维整图向量和 10 项检索证据",
        "线性头输出 1 个帧级 logit",
        "人工整帧类别监督二元交叉熵",
        "损失更新分类头与 Instruct rank-4 LoRA",
    ], theme=blue)
    d.card(1220, 742, 520, 167, "检测损失与权重更新", [
        "单窗像素与人工框共同计算检测损失",
        "更新检测相关参数",
        "图像骨干与文本编码器冻结",
        "输出　当轮 DINO 检测权重",
    ], theme=purple)
    d.arrow((580, 871), (640, 871), color=TEAL)
    d.arrow((320, 909), (320, 963), color=TEAL)
    d.arrow((900, 909), (900, 963), color=BLUE)
    d.arrow((1480, 909), (1480, 963), color=PURPLE)
    d.card(60, 963, 1680, 109, "⑤ 保存该轮权重并运行整套验证推理",
           ["Embedding 适配器、训练参考库、Instruct 适配器、线性分类头、DINO 检测权重随同一轮使用。",
            "输出验证帧的分类分数与五窗候选。在验证负帧误出框预算 5% 内选择阳性正确出框率最高的阈值。"])
    d.arrow((900, 1072), (900, 1101), (465, 1101), (465, 1132))
    d.arrow((900, 1072), (900, 1101), (1335, 1101), (1335, 1132))
    d.card(60, 1132, 810, 110, "第 1–4 轮结束",
           ["保存验证指标与逐帧结果。", "由本组检查点恢复参数和优化器状态，进入下一轮。"])
    d.card(930, 1132, 810, 110, "第 5 轮结束",
           ["冻结第 5 轮权重和验证阈值，运行各组测试。", "两组另对比共同留出的 265 张原图。"])
    d.footer(1299, "图 A　微调动机、五轮训练与检查点关系",
             "两套 Qwen 采用原生 BF16。DINO 采用 BF16 混合精度。单卡分阶段更新，Instruct 与二分类头共用一次分类反向传播。")
    d.save("最新五视图联合微调_训练架构")


def image_panel(d):
    d.rectangle(60, 152, 1680, 235)
    d.text(80, 168, "输入一张极光原图，生成固定五视图", size=17.3, bold=True)
    with Image.open(SAMPLE) as file:
        image = file.convert("RGB")
    w, h = image.size
    tw, th = (55 * w + 99) // 100, (55 * h + 99) // 100
    right, bottom = w - tw, h - th
    areas = [(0, 0, w, h), (0, 0, tw, th), (right, 0, w, th),
             (0, bottom, tw, h), (right, bottom, w, h)]
    names = ("整图", "左上", "右上", "左下", "右下")
    for index, (name, box) in enumerate(zip(names, areas, strict=True)):
        x, y, side = 84 + index * 170, 211, 127
        d.ax.imshow(image.crop(box), extent=(x, x + side, y + side, y),
                    interpolation="antialiased", zorder=3)
        d.ax.add_patch(Rectangle((x, y), side, side, edgecolor="#9ba9b1", facecolor="none", lw=0.7, zorder=4))
        d.text(x + side/2, y + side + 8, name, size=11.8, bold=True, center=True)
    d.text(994, 220, "440 × 440 原图示例", size=15, bold=True)
    d.text(994, 259, "四个象限均为 242 × 242，相邻窗重叠 44 px。", size=13, color=MUTED)
    d.text(994, 296, "保留每个视图在原图中的左上角偏移。", size=13, color=MUTED)
    d.text(994, 333, "Instruct 读整图，Embedding 与 DINO 读五个视图。", size=13, color=MUTED)


def inference():
    d = Diagram(1310, "极光涡旋识别与定位｜推理架构",
                "轮末离线推理使用该组同一轮的检查点。所有评估帧先计算分类分数和 DINO 候选，再统一应用门控。")
    image_panel(d)
    for center in (320, 900, 1480):
        d.arrow((center, 387), (center, 446))
    teal, blue, purple = (TEAL, TEAL_BG), (BLUE, BLUE_BG), (PURPLE, PURPLE_BG)
    d.card(60, 446, 520, 165, "Qwen Embedding · 五视图", [
        "用当轮适配器分别编码五个视图",
        "与训练库同尺度的正、负参考向量做余弦比较",
        "对每类保留最高相似度，排除同一拍摄时刻",
        "输出　5 个视图 × 2 个分数",
    ], theme=teal)
    d.card(640, 446, 520, 165, "Qwen Instruct · 整图", [
        "完整原图 + 固定形态提示",
        "提取最后提示位置的隐藏状态",
        "对隐藏向量进行层归一化",
        "输出　2,560 维整图向量",
    ], theme=blue)
    d.card(1220, 446, 520, 165, "Grounding DINO · 五视图", [
        "每个视图使用同一套当轮定位权重",
        "固定英文短语  locally curling auroral arc.",
        "各窗输出候选框、查询索引与匹配分数",
        "保存原图尺度所需的窗口位置",
    ], theme=purple)
    d.arrow((320, 611), (320, 708), (640, 708), color=TEAL)
    d.arrow((900, 611), (900, 664), color=BLUE)
    d.arrow((1480, 611), (1480, 664), color=PURPLE)
    d.card(640, 664, 520, 116, "整图二分类头", [
        "拼接整图向量和 10 项检索分数",
        "线性层输出单个帧级 logit",
    ], theme=blue)
    d.card(1220, 664, 520, 143, "坐标回映与全局第一框", [
        "各窗口的有效框按偏移映回原图坐标",
        "跨窗口按匹配分数选最高分",
        "同分按整图、四象限、查询索引顺序处理",
    ], theme=purple)
    d.arrow((900, 780), (900, 825), color=BLUE)
    d.diamond(900, 883, 465, 116, "整帧是否放行？", "帧级 logit ≥ 验证阈值")
    d.arrow((667.5, 883), (330, 883), (330, 984), color=BLUE)
    d.text(478, 846, "低于阈值", size=12.4, bold=True, color=BLUE)
    d.arrow((1132.5, 883), (1245, 883), (1245, 984), color=BLUE)
    d.text(1160, 846, "达到阈值", size=12.4, bold=True, color=BLUE)
    d.arrow((1480, 807), (1480, 984), color=PURPLE)
    d.card(60, 984, 530, 111, "判为非涡旋", ["输出　[]", "记录帧级分数与阴性判决。"])
    d.card(935, 984, 805, 111, "判为涡旋", [
        "存在有效候选 → 只输出最高分的一个原图框。",
        "无有效候选 → 输出 []，保留阳性判决。",
    ])
    d.footer(1148, "图 B　轮末推理、门控与输出",
             "评价以完整帧为单位。阳性正确出框要求最终框与任一人工真框的 IoU ≥ 0.50，阴性误出框按最终有框的负帧统计。")
    d.save("最新五视图联合微调_推理架构")


if __name__ == "__main__":
    training()
    inference()
