"""Complete proposed five-view inference with retrieval-augmented prompting."""

from matplotlib.patches import Rectangle
from PIL import Image

from draw_joint_five_view import BLUE, BLUE_BG, MUTED, PURPLE, PURPLE_BG, SAMPLE, TEAL, TEAL_BG, Diagram


def view_panel(d):
    d.rectangle(60, 280, 1680, 220)
    d.text(80, 294, "从同一原图生成五视图", size=16.8, bold=True)
    with Image.open(SAMPLE) as source:
        image = source.convert("RGB")
    w, h = image.size
    tw, th = (55 * w + 99) // 100, (55 * h + 99) // 100
    x1, y1 = w - tw, h - th
    views = [("全图", (0, 0, w, h)), ("左上", (0, 0, tw, th)), ("右上", (x1, 0, w, th)),
             ("左下", (0, y1, tw, h)), ("右下", (x1, y1, w, h))]
    for index, (label, box) in enumerate(views):
        x, y, side = 85 + index * 162, 336, 118
        d.ax.imshow(image.crop(box), extent=(x, x + side, y + side, y), interpolation="antialiased", zorder=3)
        d.ax.add_patch(Rectangle((x, y), side, side, facecolor="none", edgecolor="#899ba7", lw=.7, zorder=4))
        d.text(x + side/2, 463, label, size=11.5, center=True)
    d.text(1000, 337, "真实极光图示例", size=15, bold=True)
    for index, line in enumerate([
        "原图 440 × 440，四个象限各 242 × 242。",
        "相邻象限重叠 44 像素，保存窗口原点。",
        "同一组视图供 Embedding 检索和 DINO 定位。",
    ]):
        d.text(1000, 374 + index * 32, line, size=12.5, color=MUTED)


def draw():
    d = Diagram(1935, "极光涡旋识别与定位｜完整推理架构",
                "拟议新版　五视图检索形态文字，整图判别与动态提示生成，五视图定位。")
    d.card(620, 156, 560, 82, "输入一张极光原图", ["同一张图作为三路视觉输入的来源。"])
    d.arrow((900, 238), (900, 280))
    view_panel(d)
    d.arrow((340, 500), (340, 545), color=TEAL)
    d.arrow((900, 500), (900, 953), color=BLUE)
    d.arrow((1485, 500), (1485, 1441), color=PURPLE)
    d.text(916, 672, "只取整图像素", size=12.6, color=BLUE, bold=True)
    d.text(1501, 1272, "五视图像素", size=12.6, color=PURPLE, bold=True)

    teal, blue, purple = (TEAL, TEAL_BG), (BLUE, BLUE_BG), (PURPLE, PURPLE_BG)
    d.card(60, 545, 560, 107, "Qwen Embedding · 逐视图编码", [
        "分别编码原图与四个象限，得到五个查询向量。",
    ], theme=teal)
    d.arrow((340, 652), (340, 690), color=TEAL)
    d.card(60, 690, 560, 141, "同尺度检索形态描述", [
        "整图查询整图参考，象限查询局部参考。",
        "检索相似的涡旋描述及形似非涡旋描述。",
        "参考库从训练资料构建，排除同源观测。",
    ], theme=teal)
    d.arrow((340, 831), (340, 873), color=TEAL)
    d.card(60, 873, 560, 164, "筛选参考并组装输入文本", [
        "对重复检索结果去重，保留参考来源视图。",
        "保留亮弧、卷头、返回段等完整形态描述。",
        "将参考描述和固定判别、提示生成指令",
        "一起交给 Instruct。",
    ], theme=teal)
    d.arrow((620, 1008), (665, 1008), color=TEAL)
    d.card(665, 953, 475, 132, "Qwen Instruct · 整图", [
        "读取整图及参考描述与指令。",
        "看图核查参考描述中的可见结构。",
        "分类头与文本生成分支分别输出。",
    ], theme=blue)
    d.arrow((788, 1085), (788, 1109), (770, 1109), (770, 1133), color=BLUE)
    d.arrow((1062, 1085), (1062, 1109), (1195, 1109), (1195, 1133), color=BLUE)
    d.card(555, 1133, 430, 107, "帧级二分类头", [
        "输出类别分数，与验证集阈值比较。",
    ], theme=blue)
    d.card(1005, 1133, 393, 107, "生成动态定位提示", [
        "输出一条包含视觉细节的英文描述。",
    ], theme=blue)
    d.arrow((770, 1240), (770, 1271), color=BLUE)
    d.diamond(770, 1325, 400, 108, "判为涡旋？", "帧级分数达到验证阈值")
    d.arrow((570, 1325), (295, 1325), (295, 1441), color=BLUE)
    d.text(390, 1289, "非涡旋", size=12.7, color=BLUE, bold=True)
    d.card(60, 1441, 470, 110, "最终输出空框", [
        "帧级判决为非涡旋，检测框为 []。",
    ])
    d.arrow((970, 1325), (1033, 1325), (1033, 1441), color=BLUE)
    d.text(995, 1289, "涡旋", size=12.7, color=BLUE, bold=True)
    d.arrow((1195, 1240), (1195, 1441), color=BLUE)
    d.text(1212, 1272, "动态定位提示", size=12.6, color=BLUE, bold=True)
    d.card(920, 1441, 820, 132, "Grounding DINO · 五视图", [
        "同一条动态定位提示分别用于五个视图。",
        "提示为空或无法解析时，使用固定短语。",
        "输出各视图的多个候选框与匹配分数。",
    ], theme=purple)
    d.arrow((1330, 1573), (1330, 1612), color=PURPLE)
    d.card(920, 1612, 820, 105, "坐标回映与全局排序", [
        "候选框映回原图，在五窗中取分数最高的有效框。",
    ], theme=purple)
    d.arrow((1330, 1717), (1330, 1757))
    d.card(920, 1757, 820, 107, "最终输出", [
        "有有效候选则输出一个原图框，否则保持涡旋判决并输出 []。",
    ])
    d.ax.plot([60, 1740], [1887, 1887], color="#d4dce1", lw=.8)
    d.text(60, 1900, "Embedding 和 DINO 读取五视图，Instruct 使用整图核查检索文字并生成定位提示。",
           size=11.8, color=MUTED)
    d.save("新版完整推理架构_五视图检索与动态定位")


if __name__ == "__main__":
    draw()
