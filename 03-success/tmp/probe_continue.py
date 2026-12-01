"""验证「继续写」：先用 220 上限造一次截断，再把半截回答喂回去继续生成。"""
import sys

sys.path.insert(0, r"D:\success\qwen_call_demo_20261119")
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import qwen_core

PROMPT = ("这是一张全天空极光相机拍摄的灰度图像，鱼眼镜头对准天顶，八边形是相机外壳遮挡。"
          "请详细描述这张图：位置、主要走向、明暗分布、弯曲方向、是否有回折或近闭合、"
          "亮带之间是否有暗缝或断续、画面边缘还有什么。请分五点写，每点两三句话。")
IMG = r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png"

model, processor, quant = qwen_core.load_instruct(qwen_core.INSTRUCT_DIR)
print("loaded", quant, flush=True)

r = qwen_core.answer_image(model, processor, IMG, PROMPT, max_new_tokens=220)
print(f"[1] tokens={r['new_tokens']} truncated={r['truncated']}")
print("tail:", repr(r["answer"][-60:]))

c = qwen_core.continue_answer(model, processor, IMG, PROMPT, r["answer"])
print(f"[2] extra={c['new_tokens']} truncated={c['truncated']} seconds={c['seconds']}")
print("extra head:", repr(c["text"][:80]))
print("combined tail:", repr((r["answer"] + c["text"])[-120:]))
