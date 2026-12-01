"""算法图生成器。流程：真实模块与分支 → 原生矢量节点 → SVG 与 300 DPI PNG。"""

from dataclasses import dataclass
from pathlib import Path

from .config import PACKAGE


@dataclass(frozen=True)
class Node:
    key: str
    label: str
    x: float
    y: float
    kind: str = "step"


@dataclass(frozen=True)
class Edge:
    start: str
    end: str
    start_side: str = "right"
    end_side: str = "left"


def draw_chart(title, subtitle, nodes, edges, target: Path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.font_manager import FontProperties, findfont
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    matplotlib.rcParams["svg.fonttype"] = "none"
    font = FontProperties(family=["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"])
    resolved = FontProperties(fname=findfont(font))
    figure, axis = plt.subplots(figsize=(13.1, 5.4), facecolor="white")
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.axis("off")
    figure.subplots_adjust(left=0.035, right=0.965, bottom=0.07, top=0.80)
    figure.text(0.05, 0.92, title, fontproperties=resolved, size=22, color="#182a3b")
    figure.text(0.05, 0.85, subtitle, fontproperties=resolved, size=11, color="#405464")
    width, height = 0.16, 0.16
    offsets = {"left": (-width / 2, 0), "right": (width / 2, 0),
               "top": (0, height / 2), "bottom": (0, -height / 2)}
    coordinates = {node.key: node for node in nodes}

    def port(node_id, side):
        node = coordinates[node_id]
        dx, dy = offsets[side]
        return node.x + dx, node.y + dy

    for edge in edges:
        arrow = FancyArrowPatch(port(edge.start, edge.start_side), port(edge.end, edge.end_side),
                                arrowstyle="-|>", mutation_scale=13, linewidth=1.25,
                                color="#536675", shrinkA=3, shrinkB=3)
        axis.add_patch(arrow)
    for node in nodes:
        fill = {"step": "#f3f6f7", "data": "#e8f0f4", "result": "#dce9ef"}[node.kind]
        radius = 0.015 if node.kind == "step" else 0.032
        shape = FancyBboxPatch((node.x - width / 2, node.y - height / 2), width, height,
                              boxstyle=f"round,pad=0,rounding_size={radius}",
                              edgecolor="#4a5e70", facecolor=fill, linewidth=1.2)
        axis.add_patch(shape)
        axis.text(node.x, node.y, node.label, ha="center", va="center", color="#172938",
                  fontsize=11, linespacing=1.4, fontproperties=resolved)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target.with_suffix(".svg"))
    figure.savefig(target.with_suffix(".png"), dpi=300)
    plt.close(figure)


def generate(directory: Path = PACKAGE / "figures"):
    # 主流程采用上下双分支，定位统一回到原图坐标后再交给复核。
    draw_chart("图 1  双 Qwen 涡旋定位流程", "实线箭头表示单图推理中的数据流",
               [Node("frame", "待测全图", 0.10, 0.72, "data"),
                Node("tiles", "多尺度切块", 0.30, 0.72),
                Node("first", "Embedding\n首轮检索", 0.50, 0.72),
                Node("qwen", "Instruct\n坐标与定位短语", 0.70, 0.72),
                Node("dino", "Grounding DINO\n短语定位", 0.90, 0.72),
                Node("merge", "还原原图坐标\n合并候选", 0.80, 0.38),
                Node("seek", "Embedding\n候选二次检索", 0.58, 0.38),
                Node("verify", "Instruct\n紧图、宽图复核", 0.36, 0.38),
                Node("output", "输出框、证据\n及过程记录", 0.14, 0.38, "result")],
               [Edge("frame", "tiles"), Edge("tiles", "first"), Edge("first", "qwen"),
                Edge("qwen", "dino"), Edge("qwen", "merge", "bottom", "top"),
                Edge("dino", "merge", "bottom", "top"), Edge("merge", "seek", "left", "right"),
                Edge("seek", "verify", "left", "right"), Edge("verify", "output", "left", "right")],
               directory / "flow_overall")
    draw_chart("图 2  分角色多模态检索", "两轮共享检索策略，分别以待定位图块与候选框为查询",
               [Node("views", "查询紧图\n查询宽图", 0.10, 0.53, "data"),
                Node("encode", "Qwen Embedding\n紧图与宽图融合", 0.30, 0.53),
                Node("gallery", "视觉与文字库\n过滤同事件等重合", 0.50, 0.53),
                Node("positive", "适配向量空间\n相似正例／文献卡", 0.70, 0.74),
                Node("negative", "冻结向量空间\n相似折返反例", 0.70, 0.30),
                Node("select", "按角色分配配额\n返回案例与得分", 0.90, 0.53, "result")],
               [Edge("views", "encode"), Edge("encode", "gallery"), Edge("gallery", "positive"),
                Edge("gallery", "negative"), Edge("positive", "select"), Edge("negative", "select")],
               directory / "flow_retrieval")
    draw_chart("图 3  坐标还原与候选复核", "候选名次提供排序优先级，保留分支、切块及原始分数",
               [Node("qwen", "Qwen 局部坐标\n归一化 0–1000", 0.12, 0.73, "data"),
                Node("dino", "DINO 局部坐标\n查询分数", 0.12, 0.31, "data"),
                Node("scale", "缩放到切块像素\n加切块原图偏移", 0.32, 0.52),
                Node("merge", "按 IoU 合并\n保留来源", 0.53, 0.52),
                Node("query", "候选紧图宽图\n二次检索与复核", 0.73, 0.52),
                Node("save", "保存判定理由\n输出支持形态的框", 0.91, 0.52, "result")],
               [Edge("qwen", "scale"), Edge("dino", "scale"), Edge("scale", "merge"),
                Edge("merge", "query"), Edge("query", "save")],
               directory / "flow_candidates")
    draw_chart("图 4  人工监督与模型适配", "共享日期、事件或原图哈希的记录进入同一划分",
               [Node("annotations", "历史框与人工\n形态复核", 0.10, 0.55, "data"),
                Node("split", "观测分组\n确定训练划分", 0.30, 0.55),
                Node("triplets", "跨组图像／图文\n对比样本", 0.51, 0.77),
                Node("sft", "定位与复核\n多模态监督", 0.51, 0.30),
                Node("adapter", "Embedding 投影\n或对比 LoRA", 0.71, 0.77),
                Node("lora", "Instruct LoRA\n只监督助手回复", 0.71, 0.30),
                Node("report", "权重、损失\n独立评估", 0.91, 0.55, "result")],
               [Edge("annotations", "split"), Edge("split", "triplets"), Edge("split", "sft"),
                Edge("triplets", "adapter"), Edge("sft", "lora"), Edge("adapter", "report"),
                Edge("lora", "report")],
               directory / "flow_training")


if __name__ == "__main__":
    generate()
