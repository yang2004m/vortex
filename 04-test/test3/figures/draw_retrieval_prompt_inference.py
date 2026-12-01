"""Draw the proposed text-retrieval and dynamic-prompt inference flow."""

from matplotlib.patches import Rectangle
from PIL import Image

from draw_joint_five_view import (
    ARROW, BLUE, BLUE_BG, MUTED, PURPLE, PURPLE_BG, SAMPLE, TEAL, TEAL_BG, Diagram,
)


def five_view_panel(d):
    d.rectangle(1210, 299, 530, 241, fill=PURPLE_BG)
    d.text(1230, 313, "同一原图生成五视图", color=PURPLE, bold=True, size=16.2)
    d.text(1230, 352, "整图保留，四个象限互相重叠。", color=MUTED, size=12.5)
    with Image.open(SAMPLE) as original:
        image = original.convert("RGB")
    width, height = image.size
    tile_w, tile_h = (55 * width + 99) // 100, (55 * height + 99) // 100
    right, bottom = width - tile_w, height - tile_h
    crops = (
        ("整图", (0, 0, width, height)),
        ("左上", (0, 0, tile_w, tile_h)),
        ("右上", (right, 0, width, tile_h)),
        ("左下", (0, bottom, tile_w, height)),
        ("右下", (right, bottom, width, height)),
    )
    for index, (title, box) in enumerate(crops):
        x, y, side = 1234 + 98 * index, 387, 78
        d.ax.imshow(image.crop(box), extent=(x, x + side, y + side, y),
                    interpolation="antialiased", zorder=3)
        d.ax.add_patch(Rectangle((x, y), side, side, edgecolor=PURPLE, facecolor="none", lw=0.6, zorder=4))
        d.text(x + side/2, 472, title, size=10.4, center=True)
    d.text(1230, 506, "保留每个窗口在原图中的坐标偏移。", color=MUTED, size=12.0)


def inference():
    d = Diagram(1660, "极光涡旋识别与定位｜新版推理流程",
                "拟议方案　用图像检索形态描述，由 Instruct 生成定位提示，再通过五视图得到原图坐标。")
    d.card(521, 151, 758, 95, "输入一张极光原图",
           ["同一张图分别用于检索、整帧判别与区域定位。"])
    d.arrow((521, 198), (325, 198), (325, 299), color=TEAL)
    d.arrow((900, 246), (900, 692), color=BLUE)
    d.arrow((1279, 198), (1475, 198), (1475, 299), color=PURPLE)
    d.text(916, 455, "原图像素", color=BLUE, bold=True, size=12.6)

    d.card(60, 299, 530, 110, "Qwen Embedding", [
        "输入　原图像素",
        "输出　与参考文本处于同一空间的图像向量",
    ], theme=(TEAL, TEAL_BG))
    d.arrow((325, 409), (325, 454), color=TEAL)
    d.card(60, 454, 530, 142, "检索形态描述", [
        "在预先编码的训练文字库中查找相似参考",
        "可检索涡旋描述和形似的非涡旋描述",
        "输出　与这张图相关的参考描述",
    ], theme=(TEAL, TEAL_BG))
    d.arrow((325, 596), (325, 641), color=TEAL)
    d.card(60, 641, 530, 124, "组装 Instruct 的输入文本", [
        "检索到的形态描述",
        "＋ 固定的整帧判别与定位提示生成指令",
    ], theme=(TEAL, TEAL_BG))
    d.arrow((590, 730), (635, 730), color=TEAL)

    d.card(635, 692, 530, 135, "Qwen Instruct", [
        "同时读取原图和组装后的文本",
        "对照图像核查参考描述中的可见结构",
        "分类头与文本生成分支分别输出",
    ], theme=(BLUE, BLUE_BG))
    five_view_panel(d)

    d.arrow((780, 827), (780, 875), color=BLUE)
    d.arrow((1060, 827), (1060, 851), (1183, 851), (1183, 875), color=BLUE)
    d.card(559, 875, 422, 111, "二分类头", [
        "输出整帧类别分数",
        "由验证阈值得到涡旋／非涡旋判决",
    ], theme=(BLUE, BLUE_BG))
    d.card(1002, 875, 415, 111, "定位提示生成", [
        "输出可定位的英文形态描述",
        "例如卷头、返回段和小暗心",
    ], theme=(BLUE, BLUE_BG))
    d.arrow((770, 986), (770, 1018), color=BLUE)
    d.diamond(770, 1077, 405, 118, "判为涡旋？", "由整帧二分类头决定")

    d.arrow((567.5, 1077), (298, 1077), (298, 1162), color=BLUE)
    d.text(391, 1040, "非涡旋", color=BLUE, bold=True, size=12.4)
    d.card(60, 1162, 480, 117, "最终输出空框", [
        "帧级判决　非涡旋",
        "检测框列表　[]",
    ])

    d.arrow((972.5, 1077), (1023, 1077), (1023, 1162), color=BLUE)
    d.text(984, 1039, "涡旋", color=BLUE, bold=True, size=12.4)
    d.arrow((1183, 986), (1183, 1162), color=BLUE)
    d.text(1197, 1050, "定位提示", color=BLUE, bold=True, size=12)
    d.arrow((1475, 540), (1475, 1162), color=PURPLE)
    d.text(1490, 1050, "五视图像素", color=PURPLE, bold=True, size=12)
    d.card(930, 1162, 810, 135, "Grounding DINO", [
        "使用同一条定位提示分别处理五个视图",
        "定位提示无效或为空时，使用固定短语",
        "输出　各视图的多个候选框与匹配分数",
    ], theme=(PURPLE, PURPLE_BG))
    d.arrow((1335, 1297), (1335, 1339), color=PURPLE)
    d.card(930, 1339, 810, 107, "候选回映与全局排序", [
        "各窗候选映回原图坐标，再按匹配分数选出最高分有效框。",
    ], theme=(PURPLE, PURPLE_BG))
    d.arrow((1335, 1446), (1335, 1483), color=ARROW)
    d.card(930, 1483, 810, 105, "最终输出", [
        "判决　涡旋　｜　有有效候选则输出一框，否则输出 []。",
    ])
    d.ax.plot([60, 1740], [1618, 1618], lw=0.8, color="#d4dce1", zorder=2)
    d.text(60, 1630, "整帧判决控制是否定位，动态文字指定要找的形态，DINO 给出候选位置。",
           size=11.7, color=MUTED)
    d.save("新版推理流程_文字检索与动态定位")


if __name__ == "__main__":
    inference()
