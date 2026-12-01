"""按部署清单绘制完整训练和推理流程，导出可编辑 SVG 和 300 DPI PNG。"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.fonttype"] = "none"

from matplotlib import pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon


@dataclass
class Box:
    key: str
    x: float
    y: float
    width: float
    height: float
    title: str
    detail: str
    role: str = "process"


COLORS = {
    "process": ("#F6F8FA", "#617182"),
    "train": ("#EAF3F9", "#416D8C"),
    "val": ("#FDF3E2", "#A77831"),
    "test": ("#F4EFF9", "#80619A"),
    "model": ("#E9F4ED", "#4D8260"),
    "result": ("#EAF3F3", "#4B7C7D"),
    "loss": ("#FFF0E9", "#A85F3E"),
}


def draw(out, policy):
    """文字位置采用英寸坐标，检查文本边界，保持 PNG 与 SVG 的节点一致。"""
    out.mkdir(parents=True, exist_ok=True)
    normal = FontProperties(family="Microsoft YaHei")
    bold = FontProperties(family="Microsoft YaHei", weight="bold")
    figure, axis = plt.subplots(figsize=(24, 40), facecolor="white")
    figure.subplots_adjust(left=0, right=1, top=1, bottom=0)
    axis.set(xlim=(0, 24), ylim=(0, 40))
    axis.axis("off")
    checks = []
    nodes = {}

    def text(x, y, value, size=14, weight=False, color="#243747", **kwargs):
        return axis.text(x, y, value, fontsize=size, color=color,
                         fontproperties=bold if weight else normal, **kwargs)

    def panel(x, y, width, height, title, background):
        axis.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=0,rounding_size=0.14",
            facecolor=background, edgecolor="#D8E0E6", linewidth=1.15, zorder=0))
        text(x + .35, y + height - .42, title, size=19, weight=True, va="center")

    def box(node):
        nodes[node.key] = node
        fill, stroke = COLORS[node.role]
        if node.role in {"train", "val", "test"}:
            slant = .13
            points = [(node.x + slant, node.y), (node.x + node.width, node.y),
                      (node.x + node.width - slant, node.y + node.height),
                      (node.x, node.y + node.height)]
            shape = Polygon(points, closed=True, facecolor=fill, edgecolor=stroke, linewidth=1.2, zorder=3)
        else:
            radius = .10 if node.role in {"model", "result"} else .025
            shape = FancyBboxPatch(
                (node.x, node.y), node.width, node.height,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=fill, edgecolor=stroke, linewidth=1.2, zorder=3)
        axis.add_patch(shape)
        title = text(node.x + node.width / 2, node.y + node.height - .25,
                     node.title, size=16.5, weight=True, ha="center", va="center", zorder=4)
        body = text(node.x + node.width / 2, node.y + (node.height - .40) / 2,
                    node.detail, size=13.8, linespacing=1.38, ha="center", va="center", zorder=4)
        checks.append((node, title, body))

    def port(key, side):
        n = nodes[key]
        return {
            "top": (n.x + n.width / 2, n.y + n.height),
            "bottom": (n.x + n.width / 2, n.y),
            "left": (n.x, n.y + n.height / 2),
            "right": (n.x + n.width, n.y + n.height / 2),
        }[side]

    def arrow(points, label="", label_at=None, color="#607486"):
        for start, end in zip(points[:-2], points[1:-1]):
            axis.plot([start[0], end[0]], [start[1], end[1]],
                      color=color, linewidth=1.3, zorder=1)
        axis.add_patch(FancyArrowPatch(
            points[-2], points[-1], arrowstyle="-|>", mutation_scale=14,
            color=color, linewidth=1.3, shrinkA=0, shrinkB=2, zorder=2))
        if label:
            x, y = label_at
            text(x, y, label, size=11.8, ha="center", va="center",
                 bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5}, zorder=5)

    def connect(start, end, start_side="bottom", end_side="top", **kwargs):
        arrow([port(start, start_side), port(end, end_side)], **kwargs)

    text(.8, 39.45, "极光涡旋系统 · 训练目的、损失函数与完整推理", size=28, weight=True, va="center")
    text(.8, 38.92, "按真实代码标明监督信号、损失和更新对象  |  Embedding 固定第 10 轮  |  Instruct 采用 12×4",
         size=15, va="center", color="#526574")
    panel(.5, 33.9, 23, 4.5, "数据准备", "#F8FAFC")
    panel(.5, 13.8, 11.25, 19.7, "Embedding · 学会检索相关案例与知识", "#FBFDFE")
    panel(12.1, 13.8, 11.4, 19.7, "Instruct · 学会判断、定位和解释", "#FBFDFE")
    panel(.5, 1.9, 23, 11.5, "推理与最终测试", "#FBFDFE")

    for node in [
        Box("source", 1, 36.3, 5.4, 1.15, "原始目录与已有标注",
            "原 train 4,380 张 · 原 val 1,095 张\n整图 0/1 标签＋复核框＋候选描述"),
        Box("split", 7.1, 36.3, 7.4, 1.15, "先按拍摄日期和原图哈希隔离",
            "训练、开发验证、测试各自成组\n测试日期的原 train 图像同步留出"),
        Box("kb", 17.3, 36.3, 5.7, 1.15, "限定训练来源的知识库",
            "71 张图像卡 · 文献原文件 54 张\n文字取 single_frame，图像再筛角色", "train"),
        Box("train", 1, 34.4, 6.3, 1.15, "训练集 3,287 张",
            "1,438 张非涡旋 · 1,849 张涡旋\n裁剪和文字跟随原图划分", "train"),
        Box("val", 8.8, 34.4, 6.4, 1.15, "开发验证集 658 张",
            "291 张非涡旋 · 367 张涡旋\n用于比较检查点与选择模型", "val"),
        Box("test", 16.6, 34.4, 6.4, 1.15, "日期隔离测试集 110 张",
            "46 张非涡旋 · 64 张涡旋\n来自原 val，选定模型后汇总", "test"),
        Box("epairs", 1.3, 30.85, 9.6, 1.5, "训练输入与监督信号",
            "查询 q 为涡旋局部图，p 为相关正例，n 为易混反例\n图搜图 27 条＋图搜文 27 条，共 9 张查询图\n图文任务使用正反例文字，正反例均与查询跨日期", "train"),
        Box("egoal", 1.3, 28.85, 9.6, 1.4, "训练目的",
            "让查询图更接近相关案例或解释，更远离易混案例\n希望检索时，正确参考排在反例之前"),
        Box("etrain", 1.3, 26.85, 9.6, 1.4, "前向编码并计算相似度",
            "Qwen3-VL-Embedding-2B＋语言层 LoRA\n最后有效 token 向量归一化，计算 q 与 p、n 的余弦"),
        Box("eloss", 1.3, 23.5, 9.6, 2.75, "实际训练损失 L_E · 平滑排序损失",
            r"$s_{+}=\cos(q,p),\quad s_{-}=\cos(q,n)$" + "\n"
            + r"$L_E=\mathrm{mean}\,[\log(1+\exp((s_{-}-s_{+})/0.10))]$" + "\n"
            + "正例比反例靠前、且分差更大时，损失下降\n代码使用 softplus，温度固定为 0.10", "loss"),
        Box("eupdate", 1.3, 21.2, 9.6, 1.7, "反向传播与参数更新",
            "AdamW 仅更新语言层的 LoRA，底模和视觉参数冻结\n目标层为 q/k/v/o 及 up/down/gate 投影\nrank 4，学习率 5e-5，每次更新累计 8 条对比记录"),
        Box("eval", 1.3, 19.05, 9.6, 1.55, "验证目的 · 检查未训练查询能否排对",
            "图搜图 8 条＋图搜文 8 条，4 张留出查询图\n成对准确率为 s+ > s- 的比例，同时记录平均分差\n验证指标来自留出样本，训练日志记录的是 L_E", "val"),
        Box("eweights", 1.3, 16.75, 9.6, 1.35, "固定第 10 轮的 Embedding 权重",
            "54 条记录，每轮 7 次更新，第 10 轮 step 70\n推理时用该 LoRA 生成检索向量并构建索引", "model"),
        Box("sft", 13, 29.75, 9.6, 2.6, "四类监督各自在教模型什么",
            "分类 3,287 条 → 判断整图有没有可见涡旋\n"
            "定位 80 条 → 生成局部框坐标及已有的定位短语\n"
            "复核 239 条 → 判断候选是否支持涡旋并给出证据\n"
            "证据解释 904 条 → 用整图、紧图、宽图核实候选说法\n"
            "共同目的为找出局部回卷，并给出图像证据", "train"),
        Box("itrain", 13, 26.85, 9.6, 2.3, "前向生成有监督的目标 JSON",
            "Qwen3-VL-4B-Instruct＋语言层 LoRA\n"
            "输入图像、提示，部分定位和复核记录附参考卡\n"
            "答案包含布尔值、坐标、短语、判定或证据文字\n"
            "这些目标都转为助手回复 token 进行监督"),
        Box("iloss", 13, 23.5, 9.6, 2.75, "实际训练损失 L_I · 助手回复交叉熵",
            r"$L_i=-\frac{1}{|T_i|}\sum_{t\in T_i}\log p_\theta(y_{i,t}\mid x_i,y_{i,<t})$" + "\n"
            + r"$L_I=\frac{1}{B}\sum_{i=1}^{B}L_i$" + "\n"
            + "T_i 为有效助手回复位置，B 为当前批次记录数\n"
            "图片、提示和补齐位置被掩蔽，四类任务共用此损失", "loss"),
        Box("iupdate", 13, 21.2, 9.6, 1.7, "12×4 反向传播与参数更新",
            "12 条并行，累计 4 次，每次最多 48 条记录更新\n"
            "按实际记录数加权平均损失，尾批保留\n"
            "AdamW 只更新语言层 q/k/v/o 的 LoRA，底模冻结"),
        Box("ival", 13, 19.05, 9.6, 1.55, "验证目的 · 判断实际输出是否更好",
            "658 张整图计算分类 F1 和平衡准确率\n"
            "36 图面板检查候选召回、最终框召回、非涡旋出框\n"
            "训练日志记录 L_I，选模型使用开发集 F1", "val"),
        Box("iweights", 13, 16.75, 9.6, 1.35, "按开发集 F1 选择 Instruct 权重",
            "每轮 94 步，累计 100 轮计划 9,400 步\n"
            "保留 adapter、优化器、随机状态和检查点比较表", "model"),
        Box("input", 1, 10.55, 6.3, 1.15, "输入测试图或新图",
            "原 val 1,095 张全量推理\n其中 110 张另作日期隔离测试汇总", "test"),
        Box("models", 8.8, 10.55, 6.4, 1.15, "加载选定模型",
            "Embedding 第 10 轮＋最佳 Instruct\n后续两轮检索与两次理解共用这些权重", "model"),
        Box("index", 16.6, 10.55, 6.4, 1.15, "建立或复用知识索引",
            "Embedding 编码紧图、宽图与文字\n索引指纹包含卡片、权重和配置"),
        Box("tiles", 1, 8.55, 6.3, 1.15, "多尺度切块",
            "尺度 1.0 / 0.70，重叠 0.35\n当前按几何预算保留 2 个定位窗口"),
        Box("retr1", 8.8, 8.55, 6.4, 1.15, "Embedding 首轮检索",
            "图搜图＋图搜文，紧宽向量 0.7 / 0.3 融合\n正例、易混反例、文字规则各取 1 条"),
        Box("locate", 16.6, 8.55, 6.4, 1.15, "Instruct 理解与定位",
            "读取图块、整图上下文与检索参考\n输出局部框和短英文形态短语"),
        Box("crop", 1, 6.55, 6.3, 1.15, "裁剪待复核候选",
            "保留候选紧图及周围宽图\n宽图扩边比例 0.65"),
        Box("merge", 8.8, 6.55, 6.4, 1.15, "还原原图坐标并合并候选",
            "合并 Qwen 框和 DINO 框并排序\nIoU 阈值 0.55，前 2 个进入复核"),
        Box("dino", 16.6, 6.55, 6.4, 1.15, "Grounding DINO 短语定位",
            "固定预训练权重，读取图块和形态短语\n短语无效时使用已配置的回退短语"),
        Box("retr2", 1, 4.55, 6.3, 1.15, "Embedding 候选二次检索",
            "用候选紧图、宽图查询同一参考库\n按角色取参考并过滤同帧、同日、同事件"),
        Box("review", 8.8, 4.55, 6.4, 1.15, "Instruct 候选复核",
            "读取候选紧图、宽图及二次检索参考\n返回支持涡旋、其他形态或证据不足"),
        Box("output", 16.6, 4.55, 6.4, 1.15, "保存最终框与判定证据",
            "支持涡旋的候选进入最终框列表\n保存证据、引用和原图叠加效果", "result"),
        Box("scene", 1, 2.55, 6.3, 1.15, "整图分类支路",
            "同一 Instruct 读取整图，输出 vortex 布尔值\n用于分类评估和逐图对照"),
        Box("reports", 8.8, 2.55, 6.4, 1.15, "验证与测试报告",
            "开发集选权重，最终测试汇总成绩\ncomparison.csv、best.json 和逐图 HTML", "result"),
        Box("audit", 16.6, 2.55, 6.4, 1.15, "每一步都有可回查产物",
            "00 输入 → 01 窗口 → 02 定位\n03 候选 → 04 裁剪复核 → 05 结果", "result"),
    ]:
        box(node)

    connect("source", "split", "right", "left")
    connect("split", "kb", "right", "left", label="训练日期", label_at=(15.9, 36.88))
    for key in ("train", "val", "test"):
        start = port("split", "bottom")
        end = port(key, "top")
        arrow([start, (start[0], 35.95), (end[0], 35.95), end])
    arrow([port("train", "bottom"), (4.15, 33.8), (6.1, 33.8), port("epairs", "top")])
    arrow([port("train", "bottom"), (4.15, 33.8), (17.8, 33.8), port("sft", "top")])
    for start, end in (("epairs", "egoal"), ("egoal", "etrain"), ("etrain", "eloss"),
                       ("eloss", "eupdate"), ("eupdate", "eval"), ("eval", "eweights"),
                       ("sft", "itrain"), ("itrain", "iloss"), ("iloss", "iupdate"),
                       ("iupdate", "ival"), ("ival", "iweights")):
        connect(start, end)
    for update, forward, route in (("eupdate", "etrain", 11.2), ("iupdate", "itrain", 22.95)):
        arrow([port(update, "right"), (route, port(update, "right")[1]),
               (route, port(forward, "right")[1]), port(forward, "right")], color="#A85F3E")
        text(route + .15, 24.6, "更新 LoRA 后处理下一批", size=11.5, rotation=90,
             ha="center", va="center", color="#925638")
    text(6.1, 15.4, "对比损失衡量训练记录的正反例分离\n检索验证用于检查留出查询的排序表现",
         size=13, ha="center", va="center", color="#526574", linespacing=1.45)
    text(17.8, 15.4, "四类任务按记录等权，数量共同决定各类任务占比\n阶段目标为 1、5、10、20，之后每 10 轮",
         size=13, ha="center", va="center", color="#526574", linespacing=1.45)
    arrow([(10.3, 16.75), (10.3, 11.7)])
    arrow([(13.6, 16.75), (13.6, 11.7)])
    connect("models", "index", "right", "left")
    arrow([port("kb", "right"), (23.75, 36.875), (23.75, 11.125), port("index", "right")])
    connect("input", "tiles")
    connect("tiles", "retr1", "right", "left")
    connect("retr1", "locate", "right", "left")
    arrow([port("index", "bottom"), (19.8, 10.08), (12, 10.08), port("retr1", "top")])
    connect("locate", "dino")
    arrow([(18.25, 8.55), (18.25, 8.10), (12, 8.10), port("merge", "top")],
          label="Qwen 直接框", label_at=(14.9, 8.10))
    connect("dino", "merge", "left", "right")
    connect("merge", "crop", "left", "right")
    connect("crop", "retr2")
    connect("retr2", "review", "right", "left")
    connect("review", "output", "right", "left")
    arrow([port("input", "left"), (.76, 11.125), (.76, 3.125), port("scene", "left")])
    connect("scene", "reports", "right", "left")
    arrow([port("output", "bottom"), (19.8, 4.1), (12, 4.1), port("reports", "top")])
    connect("output", "audit")

    text(.8, 1.43, "图 1  训练目的、损失与完整推理。损失计算来自 training.py，开发验证评分来自 evaluation.py 与检查点评分脚本。",
         size=13, va="center")
    text(.8, 1.01, "拍摄日期作为事件代理。定位验证仅含 4 张正框图。新机 BF16 修复版本尚未完成训练验证。",
         size=13, va="center", color="#6C5439")
    text(.8, .57, "来源为部署副本中的 data_policy.json、training.py、pipeline.py 与训练和验证调度脚本，数据清单已逐项核对。",
         size=12.5, va="center", color="#526574")

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    for node, title, body in checks:
        low = axis.transData.transform((node.x + .08, node.y + .07))
        high = axis.transData.transform((node.x + node.width - .08, node.y + node.height - .07))
        for artist in (title, body):
            extent = artist.get_window_extent(renderer)
            if extent.x0 < low[0] or extent.x1 > high[0] or extent.y0 < low[1] or extent.y1 > high[1]:
                raise ValueError(f"文字超出节点 {node.key}")
        if title.get_window_extent(renderer).overlaps(body.get_window_extent(renderer)):
            raise ValueError(f"标题与正文重叠 {node.key}")
    figure.savefig(out / "flow_training_inference.svg")
    figure.savefig(out / "flow_training_inference.png", dpi=300)
    figure.savefig(out / "flow_training_inference_preview.png", dpi=100)
    plt.close(figure)
    print(f"Exported {len(nodes)} nodes with checked text boundaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    arguments = parser.parse_args()
    path = arguments.project / "aurora_qwen/runs/grouped_validation_10x4_01/data/data_policy.json"
    policy = json.loads(path.read_text(encoding="utf-8"))
    assert sum(policy["frames"]["train"].values()) == 3287
    assert sum(policy["instruct_tasks"].values()) == 4510
    assert sum(policy["frames"]["dev_val"].values()) == 658
    assert sum(policy["frames"]["held_test"].values()) == 110
    draw(arguments.out, policy)
