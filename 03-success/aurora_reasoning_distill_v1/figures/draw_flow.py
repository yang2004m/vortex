"""Render the algorithm flowchart (vortex-aurora judgment -> localization).

Pure Pillow, no graphviz. Layout is fixed-coordinate so the figure is
deterministic and re-runnable:

    python draw_flow.py
    -> algorithm_flow.png   (1720 x 2420, 1x; upscale x2 on demand)
"""
from __future__ import annotations

import os

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "algorithm_flow.png")

W, H = 1760, 2500
MAIN_X, MAIN_W = 320, 1040
CX = MAIN_X + MAIN_W // 2          # 840
BR_X, BR_W = 1400, 270
LOOP_X = 200

FONT = r"C:\Windows\Fonts\msyh.ttc"
FONT_B = r"C:\Windows\Fonts\msyhbd.ttc"

INK = "#1B2430"
BODY = "#3A4453"
MUTED = "#6B7484"
LINE = "#44506B"

PHASE = {
    "data":   ("#EAF2FB", "#3E6FA8"),
    "pred":   ("#EAF6EE", "#3C7F52"),
    "agg":    ("#FFF4E0", "#A9741F"),
    "rank":   ("#F2ECFA", "#6B4E9B"),
    "gate":   ("#FDEBEA", "#B2453F"),
    "out":    ("#E9F2F2", "#2F6F6F"),
    "gray":   ("#F4F5F7", "#7A828F"),
}


def F(size, bold=False):
    return ImageFont.truetype(FONT_B if bold else FONT, size)


def text_h(font, lines, spacing=8):
    return len(lines) * font.size + max(0, len(lines) - 1) * spacing


def box(d, y, h, title, body, phase, tsize=26, bsize=19, x=MAIN_X, w=MAIN_W):
    fill, stroke = PHASE[phase]
    d.rounded_rectangle([x, y, x + w, y + h], radius=14, fill=fill, outline=stroke, width=3)
    ft, fb = F(tsize, True), F(bsize)
    th = ft.size + (len(body) * (bsize + 8) if body else 0)
    ty = y + (h - th) / 2 - 2
    d.text((x + 28, ty), title, font=ft, fill=INK)
    by = ty + ft.size + 8
    for ln in body:
        d.text((x + 28, by), ln, font=fb, fill=BODY)
        by += bsize + 8
    return dict(x=x, y=y, w=w, h=h, cx=x + w / 2, top=y, bot=y + h,
                left=x, right=x + w)


def diamond(d, cy, w, h, lines, phase, size=20):
    fill, stroke = PHASE[phase]
    pts = [(CX, cy - h / 2), (CX + w / 2, cy), (CX, cy + h / 2), (CX - w / 2, cy)]
    d.polygon(pts, fill=fill, outline=stroke, width=3)
    f = F(size, True)
    lh = size + 6
    ty = cy - (len(lines) * lh) / 2
    for ln in lines:
        tw = d.textlength(ln, font=f)
        d.text((CX - tw / 2, ty), ln, font=f, fill=INK)
        ty += lh
    return dict(cx=CX, cy=cy, top=cy - h / 2, bot=cy + h / 2,
                left=CX - w / 2, right=CX + w / 2)


def arrow(d, x, y1, y2, label=None, color=LINE, width=3):
    d.line([x, y1, x, y2 - 12], fill=color, width=width)
    d.polygon([(x, y2), (x - 9, y2 - 14), (x + 9, y2 - 14)], fill=color)
    if label:
        f = F(17, True)
        d.text((x + 10, (y1 + y2) / 2 - 26), label, font=f, fill=MUTED)


def harrow(d, x1, x2, y, label=None, color=LINE, width=3):
    d.line([x1, y, x2 - 12, y], fill=color, width=width)
    d.polygon([(x2, y), (x2 - 14, y - 9), (x2 - 14, y + 9)], fill=color)
    if label:
        f = F(17, True)
        d.text(((x1 + x2) / 2 - 8, y - 30), label, font=f, fill=MUTED)


def dashed_polyline(d, pts, color=MUTED, width=2, dash=9, gap=7):
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        dist = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        if dist < 1e-6:
            continue
        ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
        t = 0.0
        while t < dist:
            t2 = min(t + dash, dist)
            d.line([x1 + ux * t, y1 + uy * t, x1 + ux * t2, y1 + uy * t2],
                   fill=color, width=width)
            t += dash + gap


def main():
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)

    # ---------------- title ----------------
    d.text((MAIN_X - 40, 38), "涡旋极光判读与定位算法流程", font=F(48, True), fill=INK)
    d.text((MAIN_X - 38, 108),
           "rubric v1 ｜ 单帧可见证据约束 ｜ 对应 AuroraAlign-ECPR 的 checklist 臂",
           font=F(22), fill=MUTED)
    d.line([MAIN_X - 40, 158, MAIN_X + MAIN_W + 40, 158], fill="#D6DBE3", width=2)

    # ---------------- stage A ----------------
    a1 = box(d, 186, 96, "① 输入单帧全天空图像",
             ["440 × 440 · 8 bit 灰度 · 鱼眼 180° 视场"], "data")
    a2 = box(d, 316, 96, "② 数据体检",
             ["真实编码（本例 PNG 伪装 .jpg）· 饱和像素占比 · 有效圆形视场"], "data")
    a3 = box(d, 446, 96, "③ 显示增强（不改物理量）",
             ["log10(I+1) 拉伸 · 大尺度背景扣除 · 只用于找结构"], "data")
    a4 = box(d, 576, 96, "④ 候选框生成",
             ["多尺度滑窗 + 形态提案 → N 个 crop（推理不使用真值框）"], "data")

    # ---------------- stage B: predicates ----------------
    by0, bh = 710, 512
    fill, stroke = PHASE["pred"]
    d.rounded_rectangle([MAIN_X, by0, MAIN_X + MAIN_W, by0 + bh],
                        radius=16, fill=fill, outline=stroke, width=3)
    d.text((MAIN_X + 26, by0 + 18), "⑤ 四谓词独立打分：每个 crop 单独判，输出 0 / 1 / −1",
           font=F(26, True), fill=INK)

    preds = [
        ("P1", "绕行 WRAP", "中线绕同一中心累计 ≥180°？   1=是   0=只折角/台阶    −1=看不清"),
        ("P2", "内部暗缝 SEAM", "带内夹沿带暗线、两端被亮辐射包住？   1=两层幕叠置   0=暗湾开敞"),
        ("P3", "暗核 CORE", "中心辐射亏缺、被亮臂包住 ≥180°？   1=是   0=开敞/两弧之间空隙"),
        ("P4", "射线束 RAYS", "折点上方有扇形细条纹？   1=有方向性   0=仅弥散增亮"),
    ]
    ry = by0 + 66
    for tag, name, q in preds:
        d.rounded_rectangle([MAIN_X + 24, ry, MAIN_X + MAIN_W - 24, ry + 74],
                            radius=10, fill="white", outline="#C9DCCF", width=2)
        d.rounded_rectangle([MAIN_X + 36, ry + 22, MAIN_X + 100, ry + 52],
                            radius=8, fill=stroke, outline=stroke)
        tw = d.textlength(tag, font=F(19, True))
        d.text((MAIN_X + 68 - tw / 2, ry + 25), tag, font=F(19, True), fill="white")
        d.text((MAIN_X + 116, ry + 10), name, font=F(22, True), fill=INK)
        d.text((MAIN_X + 116, ry + 42), q, font=F(17), fill=BODY)
        ry += 84

    sy = by0 + bh - 68
    d.rounded_rectangle([MAIN_X + 24, sy, MAIN_X + MAIN_W - 24, sy + 52],
                        radius=10, fill="#FFF9E6", outline="#A9741F", width=2)
    d.text((MAIN_X + 38, sy + 12),
           "curl_grade = P1+P2+P3+P4（0–4）    ｜    任一 crop 的 −1 ≥ 3 个 → 不可判，不参与求和",
           font=F(19, True), fill="#6B4A12")

    # ---------------- stage C: unjudgeable branch ----------------
    dm1 = diamond(d, 1308, 340, 104, ["−1 个数 ≥ 3 ？"], "agg")
    unj = box(d, 1258, 100, "uncertain", ["不可判 → 转人工或邻帧"], "gray",
              tsize=22, bsize=17, x=BR_X, w=BR_W)

    # ---------------- stage C: aggregate ----------------
    c1 = box(d, 1396, 132, "⑥ 聚合判定",
             ["curl_grade 分级：4 强卷曲 · 3 可能 · 2 弱 · 1 仅折叠 · 0 非目标",
              "is_target = P1≥1 或 P2=1 或（P3=1 且明显折返）→ 定位用，兼容 fold/arc-return 正类"],
             "agg")
    c2 = box(d, 1562, 132, "⑦ 成对比较（同一图像的两候选）",
             ["先比 curl_grade → 平手比 P2（最难伪造）→ 再比 P1 → 仍平手 tie",
              "visibility=poor 或 −1≥3 → uncertain，不做硬判"],
             "rank")
    c3 = box(d, 1728, 104, "⑧ 偏好图排序",
             ["Bradley–Terry / 图排序 → 每图 top-1 框 + 排序分"], "rank")

    # ---------------- stage D: gates ----------------
    dm2 = diamond(d, 1928, 470, 120,
                  ["winner_mismatch ≤ 20%", "且 Δorder_consistency ≥ 0.05 ？"], "gate", size=19)
    rej = box(d, 1873, 110, "回退", ["收紧提示词 / 换 patch 表征", "不训练学生模型"], "gray",
              tsize=22, bsize=17, x=BR_X, w=BR_W)

    e1 = box(d, 2084, 120, "⑨（可选）L3 LoRA 蒸馏",
             ["r=16，只对 JSON 段算 loss；标签由 derived_winner 生成，不用模型自报 winner"], "out")
    e2 = box(d, 2238, 140, "⑩ 输出",
             ["框 (x0,y0,x1,y1) · curl_grade · 证据类型 · 置信度",
              "声明：单帧只能判“涡旋状”；是否真旋转须邻帧序列验证"], "out")

    # ---------------- arrows ----------------
    for a, b in [(a1, a2), (a2, a3), (a3, a4), (a4, dict(top=by0))]:
        arrow(d, CX, a["bot"], b["top"])
    arrow(d, CX, by0 + bh, dm1["top"])
    harrow(d, dm1["right"], BR_X, dm1["cy"], "是")
    arrow(d, CX, dm1["bot"], c1["top"], "否")
    arrow(d, CX, c1["bot"], c2["top"])
    arrow(d, CX, c2["bot"], c3["top"])
    arrow(d, CX, c3["bot"], dm2["top"])
    harrow(d, dm2["right"], BR_X, dm2["cy"], "否")
    arrow(d, CX, dm2["bot"], e1["top"], "是")
    arrow(d, CX, e1["bot"], e2["top"])

    # ---------------- loop back ----------------
    # right margin -> over the top of stage 5 -> down into its header
    loop_x = 1700
    pts = [(BR_X + BR_W, dm2["cy"]), (loop_x, dm2["cy"]),
           (loop_x, 690), (1200, 690), (1200, by0 - 2)]
    dashed_polyline(d, pts, color="#B2453F", width=2)
    d.polygon([(1200, by0), (1191, by0 - 14), (1209, by0 - 14)], fill="#B2453F")
    d.text((1400, 1992), "回到 ⑤ 重跑，不进入蒸馏",
           font=F(17, True), fill="#B2453F")

    # ---------------- legend ----------------
    lx, ly = MAIN_X - 40, 2424
    items = [("数据准备", "data"), ("四谓词打分", "pred"), ("聚合判定", "agg"),
             ("成对排序", "rank"), ("审计门", "gate"), ("输出 / 蒸馏", "out")]
    for name, ph in items:
        fill, stroke = PHASE[ph]
        d.rounded_rectangle([lx, ly, lx + 26, ly + 20], radius=5, fill=fill, outline=stroke, width=2)
        d.text((lx + 34, ly - 1), name, font=F(18), fill=BODY)
        lx += 34 + d.textlength(name, font=F(18)) + 34
    d.text((MAIN_X - 40, ly + 32),
           "圆角框 = 处理步骤    ◆ = 判定    ── 实线 = 主流程    - - 虚线 = 回退",
           font=F(17), fill=MUTED)

    img.save(OUT)
    print("saved", OUT, img.size)


if __name__ == "__main__":
    main()
