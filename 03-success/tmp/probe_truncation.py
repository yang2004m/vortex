"""跑一次容易触发上限的长回答，确认是否被 max_new_tokens 截断。"""
import sys
from pathlib import Path

sys.path.insert(0, r"D:\success\qwen_call_demo_20261119")
import torch
import qwen_core

PROMPT = ("这是一张全天空极光相机拍摄的灰度图像，鱼眼镜头对准天顶，八边形是相机外壳遮挡。"
          "请详细描述这张图：位置、主要走向、明暗分布、弯曲方向、是否有回折或近闭合、"
          "亮带之间是否有暗缝或断续、画面边缘还有什么。请分五点写，每点两三句话。")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

model, processor, quant = qwen_core.load_instruct(qwen_core.INSTRUCT_DIR)
print("loaded", quant, flush=True)

for cap in (220, 512):
    r = qwen_core.answer_image(model, processor,
                               r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png",
                               PROMPT, max_new_tokens=cap)
    print(f"\n=== max_new_tokens={cap} -> {r['new_tokens']} tokens, "
          f"{r['seconds']}s, truncated={r.get('truncated')} ===")
    print(r["answer"][-200:])
