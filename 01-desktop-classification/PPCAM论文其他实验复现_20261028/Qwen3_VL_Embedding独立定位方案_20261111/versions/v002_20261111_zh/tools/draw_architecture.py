# -*- coding: utf-8 -*-
"""方案 V1 架构图（唯一正式版本）。

历史：v1 初版 → v2 按 revise/001.md 修订 → v3 按 revise/002.md 修订；
用户确认后只保留本文件，输出 figures/架构图_V1.png。

要点：
1. 两条输入路径共享同一套冻结权重，各自独立编码、各自取最后有效 token；
   待匹配的形态描述绝不进入图像输入。
2. 组内分数按“逐条相似度取均值”，预平均可加速但不得再归一化。
3. ⑥ 定义 a、d 与 m = a − d；⑦ 区分 Z2（argmax m + 双阈值）与 Z1（argmax a + 单阈值）。
4. 旧 B 组候选接入“候选并集”节点，仅 Z7 使用。
5. 校准仅用标签已确认、框规则明确的合成验证集。
6. DeepStack 为配置索引（从 0 起）；instruction 与 chat template 对两条路径同时生效。

输出：figures/架构图_V1.png
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DengXian"]
plt.rcParams["axes.unicode_minus"] = False

C_IMG = ("#E8F0FB", "#3B6EA5")
C_TXT = ("#FDF2E3", "#B4762A")
C_TRUNK = ("#DCE7F7", "#2E5C8A")
C_PIPE = ("#EAF5EA", "#4A7C59")
C_SIDE = ("#F3F0FA", "#6B5B95")
C_WARN = ("#FDECEA", "#B03A2E")
C_INK = "#1F2933"
C_MUTED = "#4B5563"

W, H = 18.0, 11.0

fig = plt.figure(figsize=(W, H), dpi=170)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")


def box(x, y, w, h, text, colors, fs=10.6, lw=1.5, weight="normal", ink=C_INK):
    fc, ec = colors
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.02,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
        )
    )
    ax.text(
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center", fontsize=fs, color=ink,
        linespacing=1.5, zorder=3, fontweight=weight,
    )


def arrow(xy_from, xy_to, color="#37474F", connectionstyle="arc3,rad=0", lw=1.5):
    ax.annotate(
        "", xy=xy_to, xytext=xy_from,
        arrowprops=dict(
            arrowstyle="-|>", color=color, lw=lw,
            shrinkA=1.5, shrinkB=1.5, connectionstyle=connectionstyle,
            mutation_scale=13,
        ),
        zorder=4,
    )


def title(x, y, text, fs=15.0):
    ax.text(x, y, text, ha="left", va="center", fontsize=fs,
            color="#16324F", fontweight="bold")


# ============================================================
# A. 模型内部：两条独立编码路径
# ============================================================
title(0.30, 10.62,
      "A  模型内部：同一个冻结检查点的两条独立编码路径（推理与校准，不是训练流程）")

ax.add_patch(
    Rectangle((0.22, 4.90), 17.56, 5.40, facecolor="none",
              edgecolor="#9FB3C8", linewidth=1.1, linestyle=(0, (6, 4)), zorder=1)
)
ax.text(0.40, 10.08, "Qwen3-VL-Embedding-2B · BF16 前向 · 2048 维 · 余弦相似度 · 全部参数冻结",
        ha="left", va="center", fontsize=9.6, color="#5B7A99")

LEFT_X, RIGHT_X, COL_W = 0.50, 13.00, 4.50
ROW1, ROW2, ROW3, BH = 8.80, 7.62, 6.44, 0.90

box(LEFT_X, ROW1, COL_W, BH,
    "图像区域裁剪（RGB）\n候选框 b → 上下文框 c（×1.10）", C_IMG)
box(LEFT_X, ROW2, COL_W, BH,
    "官方 processor\n保持宽高比 · min/max pixels\n不补边、不拉伸成正方形", C_IMG)
box(LEFT_X, ROW3, COL_W, BH,
    "视觉塔 ViT（24 层，hidden 1024）\npatch=16 · 2×2 merge → out 2048", C_IMG)

box(RIGHT_X, ROW1, COL_W, BH,
    "形态描述文本\n语义组内 4 条主描述 + 2 条留出", C_TXT)
box(RIGHT_X, ROW2, COL_W, BH,
    "固定 instruction（system 位）\n与图像路径使用同一句", C_TXT)
box(RIGHT_X, ROW3, COL_W, BH,
    "chat template + tokenizer\n保存 tokenizer 与模板 SHA", C_TXT)

for x in (LEFT_X + COL_W / 2, RIGHT_X + COL_W / 2):
    arrow((x, ROW1), (x, ROW2 + BH))
    arrow((x, ROW2), (x, ROW3 + BH))

TRUNK_X, TRUNK_W = 5.33, 7.34
box(TRUNK_X, 8.25, TRUNK_W, 1.15,
    "共享同一套冻结模型权重\n图像样本与文本样本各自独立编码（可分 batch，仍是不同样本）\n分别取各自最后有效 token",
    C_TRUNK, fs=10.6, lw=2.0, weight="bold")

# 两条输入从主干底边汇入：池化框左右各留 0.30 通道，不穿越任何方框
arrow((LEFT_X + COL_W, ROW3 + BH / 2), (TRUNK_X + 0.30, 8.25),
      connectionstyle="angle,angleA=0,angleB=90,rad=0", color=C_IMG[1], lw=1.8)
arrow((RIGHT_X, ROW3 + BH / 2), (TRUNK_X + TRUNK_W - 0.30, 8.25),
      connectionstyle="angle,angleA=180,angleB=90,rad=0", color=C_TXT[1], lw=1.8)

box(TRUNK_X + 0.60, 7.02, TRUNK_W - 1.20, 0.90,
    "按 attention_mask 取各自最后一个有效 token\n→ FP32 L2 归一化 → 2048 维单位向量（逐条）",
    C_TRUNK, fs=10.4, lw=1.8)
arrow((TRUNK_X + TRUNK_W / 2, 8.25), (TRUNK_X + TRUNK_W / 2, 7.92), color=C_TRUNK[1], lw=1.8)

ax.text(TRUNK_X + TRUNK_W / 2, 6.62,
        "sim(b, t) = e_b · e_t ∈ [−1, 1]（不是概率）",
        ha="center", va="center", fontsize=11.2, color="#16324F", fontweight="bold")

ax.text(0.42, 6.05,
        "图像样本内部：视觉 token 与本样本的 instruction/模板 token 同处一条序列 —— 但绝不含待匹配的形态描述；"
        "描述只进入文本样本。",
        ha="left", va="center", fontsize=9.7, color=C_MUTED)
ax.text(0.42, 5.72,
        "冻结约束：全部参数不更新；图像端只给图片与固定 instruction（不含类别/正确描述/框/文件名）；"
        "文本端只给描述与固定 instruction（不含图片/图像 ID/答案）。",
        ha="left", va="center", fontsize=9.7, color=C_MUTED)
ax.text(0.42, 5.39,
        "失败哨兵：官方封装在视觉预处理异常时会静默把该条输入替换为 “NULL” → 项目侧必须校验实际视觉输入与 "
        "image_grid_thw，异常一律写失败，禁止把 NULL 向量当图片结果。",
        ha="left", va="center", fontsize=9.7, color=C_WARN[1], fontweight="bold")
ax.text(0.42, 5.06,
        "简化示意：省略 DeepStack（视觉层索引 5 / 11 / 17，均为配置索引、从 0 起）；instruction 与 chat template 对两条路径同时生效。",
        ha="left", va="center", fontsize=9.7, color=C_MUTED)

# ============================================================
# B. 实验流水线
# ============================================================
title(0.30, 4.62, "B  本轮实验流水线：候选只由几何决定，得分只来自完整嵌入")
ax.text(0.30, 4.37,
        "方法定位：冻结多模态嵌入模型的区域搜索与验证集校准 —— 不训练新的定位能力，效果待后续实验验证。",
        ha="left", va="center", fontsize=10.0, color="#5B7A99")

CHAIN_Y, CHAIN_H, GAP, X0 = 2.80, 1.34, 0.26, 0.25
N = 8
BW = (17.50 - GAP * (N - 1)) / N
xs = [X0 + i * (BW + GAP) for i in range(N)]

steps = [
    "① 只读数据清单\nSHA / 尺寸 / 祖先组\n分区 / 标注状态",
    "② 固定窗口候选\n4 尺度 + 整图\n步长 = 边长 × 0.5",
    "③ 候选并集\n仅 Z7 并入旧 B 组\n（≤5 局部峰值）",
    "④ 区域裁剪\nb 与上下文 c（×1.10）\n整数 floor / ceil",
    "⑤ 完整编码 + 缓存\n逐条向量\n键含模型·文本·裁剪\n·预处理·instruction",
    "⑥ 形态组分数\ns_g = 组内均值\na: max 目标组\nd: max 干扰组\nm = a − d",
    "⑦ 单框解码\nZ2: argmax m\n→ a≥τ_a 且 m≥τ_m\nZ1: argmax a\n→ 仅 a≥τ_a\n→ 框 或 null",
    "⑧ 评价\nIoU 0.5 一对一\nP / R / F1\n+ 空输出率",
]
for x, text in zip(xs, steps):
    box(x, CHAIN_Y, BW, CHAIN_H, text, C_PIPE, fs=8.6)

for i in range(N - 1):
    arrow((xs[i] + BW, CHAIN_Y + CHAIN_H / 2), (xs[i + 1], CHAIN_Y + CHAIN_H / 2), color=C_PIPE[1])

SIDE_Y, SIDE_H = 1.18, 1.00
box(xs[2], SIDE_Y, BW, SIDE_H,
    "旧 B 组候选（仅 Z7）\nobjectness ≤5 峰\nIoU>0.8 去重", C_SIDE, fs=8.8)
arrow((xs[2] + BW / 2, SIDE_Y + SIDE_H), (xs[2] + BW / 2, CHAIN_Y), color=C_SIDE[1])

box(xs[4], SIDE_Y, BW, SIDE_H,
    "冻结文本库\n逐条单位向量\n主评分仅 4 主描述\n2 留出仅 Z3", C_TXT, fs=8.8)
arrow((xs[4] + BW / 2, SIDE_Y + SIDE_H), (xs[4] + BW / 2, CHAIN_Y), color=C_TXT[1])

box(xs[6], SIDE_Y, BW, SIDE_H,
    "校准（仅合成验证集）\n标签已确认、框规则明确\n测试集禁止重校准", C_WARN, fs=8.8)
arrow((xs[6] + BW / 2, SIDE_Y + SIDE_H), (xs[6] + BW / 2, CHAIN_Y), color=C_WARN[1])

ax.text(0.32, 0.96,
        "实验轴：Z1 目标分 a ｜ Z2 差分 m ｜ Z3 留出同义句替换 ｜ Z4 语义角色错配 ｜ Z5 一轮几何细化 ｜ "
        "Z6 上下文 1.10 → 1.00 ｜ Z7 与 B 组并集（仅嵌入评分）",
        ha="left", va="center", fontsize=9.7, color=C_MUTED)
ax.text(0.32, 0.63,
        "解码顺序：先取最大候选（Z2 按 m、Z1 按 a）再判阈值；与“先过滤所有候选、再挑一个”结果不同，不得混用。"
        "空输出是正式结果，forced_top1 另行保存、不得替代。",
        ha="left", va="center", fontsize=9.7, color=C_MUTED)
ax.text(0.32, 0.30,
        "标签政策：阶段A 只报 12 类各自的组分；在确认哪些形态属目标、哪些属干扰之前，不计算 a / d、不校准、不报定位 F1——"
        "未知类不得自动当负类。",
        ha="left", va="center", fontsize=9.7, color=C_MUTED)

out = Path(__file__).resolve().parents[1] / "figures" / "架构图_V1.png"
out.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=170, facecolor="white")
print("saved:", out.name, out.stat().st_size, "bytes")
