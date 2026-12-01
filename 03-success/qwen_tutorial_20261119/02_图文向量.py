"""02 图文向量：把图片和句子都变成 2048 个数字，用它们算「像不像」。

怎么运行（二选一）：
  1) 双击同目录的「运行-02.bat」
  2) PowerShell:
     cd D:\success
     .venv\Scripts\python.exe qwen_tutorial_20261119\02_图文向量.py

和 01 的区别：
  01 的模型是「生成」——它写字。
  02 的模型是「编码」——它不写字，只把输入压成一串数字（向量）。
  向量没法直接看，但可以算两个向量的夹角：夹角小 = 语义接近。
"""

import sys
from pathlib import Path

import torch
from PIL import Image

# 复用已经写好的加载函数，省得再抄一遍 4bit/8bit 那些参数
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "qwen_call_demo_20261119"))
from qwen_core import INSTRUCTION, load_embedder

# ============================================================================
# 第 0 段：可以随便改的两个常量
# ============================================================================
IMAGE = r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png"
CAPTIONS = [                                        # 一行一句候选描述
    "一条明亮的极光弧带从画面下部中央伸向右上角，中段有明显折弯，末端变宽变亮。",
    "画面中央有一个闭合的螺旋状极光涡旋。",
    "夜空中只有均匀的暗背景，没有任何极光结构。",
    "极光带近似水平地横穿天顶，亮度沿走向基本均匀。",
]

# ============================================================================
# 第 1 段：加载编码模型
#
# 官方用法在模型目录的 scripts/qwen3_vl_embedding.py 里。这里用 load_embedder()
# 把它包了一层，因为官方脚本直接实例化时会在 6 GB 卡上报错（8bit 模型不允许 .to()）。
# 加载约 10 秒，占 2.4 GB 显存。
# ============================================================================
print("[1] 正在加载 Qwen3-VL-Embedding-2B …", flush=True)
free, total = torch.cuda.mem_get_info()
print(f"    显存：空闲 {free / 1024 ** 3:.1f} GiB / 共 {total / 1024 ** 3:.1f} GiB")
if free < 2.6 * 1024 ** 3:
    raise SystemExit(
        "    显存不够，模型装不下。\n"
        "    请关掉占显卡的程序（浏览器里的视频/地图页、ChatGPT、QQ 音乐等）后重试。\n"
        "    想看谁在占：在 PowerShell 里执行 nvidia-smi"
    )
emb = load_embedder()
print("    加载完成")


# ============================================================================
# 第 2 段：编码一张图
#
# process() 接收一个列表，每个元素是「一条输入」，可以带 text、image、instruction。
# instruction 是「你希望这段向量代表什么」，官方默认 "Represent the user's input."。
# normalize=True 会把向量长度缩成 1，这样后面两个向量点乘就等于余弦相似度。
# ============================================================================
print("\n[2] 编码图片")
img = Image.open(IMAGE).convert("RGB")
v_img = emb.process([{"image": img, "instruction": INSTRUCTION}], normalize=True)

print(f"    向量形状 {tuple(v_img.shape)}  -> 1 条 × 2048 维")
print(f"    向量长度 {float(v_img.norm()):.4f}  （归一化后应该是 1.0）")
print(f"    前 5 个数字 {v_img[0, :5].tolist()}")


# ============================================================================
# 第 3 段：一次编码多句话
#
# 传列表就是批量：一次前向算完，比一句一句算快得多。
# ============================================================================
print("\n[3] 编码 4 句候选描述")
v_txt = emb.process([{"text": t, "instruction": INSTRUCTION} for t in CAPTIONS],
                    normalize=True)
print(f"    向量形状 {tuple(v_txt.shape)}  -> 4 条 × 2048 维")


# ============================================================================
# 第 4 段：算余弦、排序
#
# 矩阵乘法 (1×2048) @ (2048×4) = (1×4)，正好是 4 个余弦值。
# 取值 -1 到 1：1 = 完全一样，0 = 无关，负数 = 意思相反。
# 实际上这个模型的相关文本大多落在 0.3 ~ 0.6，别指望出现 0.95。
# ============================================================================
print("\n[4] 图片与每句话的余弦相似度（从高到低）")
sim = (v_img @ v_txt.T)[0].float().cpu().tolist()
ranked = sorted(zip(CAPTIONS, sim), key=lambda pair: -pair[1])
for i, (caption, score) in enumerate(ranked, 1):
    print(f"    {i}. {score:+.4f}  {caption}")

gap = ranked[0][1] - ranked[1][1]
print(f"\n    第 1 名领先第 2 名 {gap:+.4f}"
      f"{'（差距很小，基本算平手）' if gap < 0.02 else ''}")


# ============================================================================
# 第 5 段：不加图，只看两句话像不像
#
# 这就是「语义检索」的原理：把库里的句子先编码存起来，来了新句子也算成向量，
# 比一比谁最近。图搜图、文搜图都是同一套做法。
# ============================================================================
print("\n[5] 两句话之间的相似度")
pair = ["一条极光弧从西南伸向东北。", "极光带斜着穿过画面，走向是西南到东北。"]
v_pair = emb.process([{"text": t, "instruction": INSTRUCTION} for t in pair], normalize=True)
print(f"    {float(v_pair[0] @ v_pair[1]):+.4f}  （意思几乎一样，所以分数高）")
