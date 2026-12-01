# 本地调用 Qwen3-VL-4B-Instruct 与 Qwen3-VL-Embedding-2B

两个模型都在本机 `D:\success` 下，纯本地加载，不联网、不起 HTTP 服务。
本目录是可直接跑的最小示例，实测数据见 `report.html` 和 `result_*.json`。

> **不想看命令和代码？** 双击 `启动-看图回答.bat` 或 `启动-比一比描述.bat` 即可，
> 图形界面的分步说明见 [使用说明.md](使用说明.md)。

## 0. 环境

| 项 | 值 |
|---|---|
| Python | `D:\success\.venv\Scripts\python.exe`（3.10.22，系统包指向 `D:\CodexEnvs\classification`） |
| torch | 2.5.1+cu124，torchvision 0.20.1，CUDA 可用 |
| transformers | 4.57.1（自带 `Qwen3VLForConditionalGeneration` / `Qwen3VLForEmbedding`） |
| GPU | RTX 2060，6 GB，sm_75（无原生 bf16，统一用 fp16） |
| 模型 | `Qwen3-VL-4B`（Instruct）、`Qwen3-VL-Embedding-2B`，均为本地目录 |

不要用系统 PATH 上的 `python`：它没装 torch。统一写全路径或先
`.\.venv\Scripts\Activate.ps1`。

## 1. Instruct：图像 + 提示词 → 文本

命令行（一条命令跑完整个流程）：

```powershell
.venv\Scripts\python.exe qwen_call_demo_20261119\instruct_demo.py `
  --image qwen_call_demo_20261119\samples\sample_N0001.png `
  --prompt "这是一张全天空极光相机（ASI）拍摄的整幅灰度图像……请用中文描述……"
```

核心就三步（`transformers` 原生接口，见 `instruct_demo.py`）：

```python
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig
from PIL import Image
import torch

MODEL = r"D:\success\Qwen3-VL-4B"
IMG   = r"D:\success\qwen_call_demo_20261119\samples\sample_N0001.png"
processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, quantization_config=bnb, device_map="auto",
    dtype=torch.float16, attn_implementation="sdpa",
    local_files_only=True).eval()

# 图 + 提示词放在同一条 user 消息里，顺序就是占位符顺序
messages = [{"role": "user", "content": [
    {"type": "image", "image": IMG},
    {"type": "text",  "text": "用中文描述这张图像的亮结构。"},
]}]
text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
inputs = processor(text=[text], images=[Image.open(IMG).convert("RGB")],
                   return_tensors="pt").to(model.device)

with torch.inference_mode():
    out = model.generate(**inputs, max_new_tokens=256, do_sample=False)
answer = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                skip_special_tokens=True)[0].strip()
```

要点：

- **图文必须同一条消息**：`apply_chat_template` 会在文本里插入
  `<|vision_start|><|image_pad|><|vision_end|>`，`processor` 再把 `image_pad`
  换成真正的 patch 特征。图片数、`<image>` 占位符数、`images=` 传入的图片数必须一致。
- 图像 token 数 ≈ 像素数 ÷ 1024：440×440 约 196 个。**Qwen3-VL 的 processor 默认
  不设像素上限**（3000×3000 会变成 8836 个 token），所以 `qwen_core` 先用
  `thumbnail` 把长边压到 `sqrt(max_pixels)`（默认 886），实测 3000² 降到 784 token，
  440² 原图不动。消息里的 `max_pixels` 字段只在走 `qwen_vl_utils.process_vision_info`
  时生效，直接传 PIL 图时是无效的。
- 6 GB 卡必须 **NF4 4-bit**：4B 的 fp16 权重约 8.7 GB，装不下。实测 4-bit 峰值
  显存 **2.82 GiB**，加载约 8–10 s，生成约 10 token/s。
- `do_sample=False`（贪心）保证同一输入可复现；`Qwen3-VL` 的
  `generation_config.json` 默认是采样的，别直接沿用。
- 输出被 `max_new_tokens` 截断时**不会报错**，只会半句话结尾。`qwen_core.answer_image`
  用「最后一个 token 是不是 EOS」判断是否截断，返回 `truncated=True/False`；
  `continue_answer` 把半截回答接在 `<|im_start|>assistant` 之后继续生成（注意不能用
  带 assistant 消息的 `apply_chat_template`，模板会补 `<|im_end|>` 让模型只吐换行）。
  GUI 里对应「继续写」按钮。实测：同一条问题 220 上限时正好 220 token、断在「无突兀」，
  512 上限时 396 token 自然收尾。

## 2. Embedding：图像 / 文本 → 2048 维向量

```powershell
.venv\Scripts\python.exe qwen_call_demo_20261119\embedding_demo.py `
  --image qwen_call_demo_20261119\samples\sample_N0001.png
```

Embedding 模型仓库自带官方脚本
`Qwen3-VL-Embedding-2B\scripts\qwen3_vl_embedding.py`（`Qwen3VLForEmbedding`、
官方 instruction、min/max_pixels、last-token pooling + L2 归一化）。demo 直接
用 importlib 载入这份官方代码，不重写模型逻辑：

```python
emb = official.Qwen3VLEmbedder(model_name_or_path=r"D:\success\Qwen3-VL-Embedding-2B",
                               max_pixels=1024*32*32, torch_dtype=torch.float16)
v_img = emb.process([{"image": img, "instruction": "Represent the user's input."}])
v_txt = emb.process([{"text":  "一条明亮的极光弧……", "instruction": "Represent the user's input."}])
cos = float(v_img[0] @ v_txt[0])     # 已 L2 归一化，点积即余弦
```

要点：

- 输出 `(N, 2048)` 的 float32，已归一化；图文相似度直接点积。
- 官方类 `__init__` 结尾写死 `.to(device)`，bitsandbytes 8-bit 模型不允许
  `.to()`，所以 demo 用 `__new__` 手工组装对象、其余方法仍复用官方实现。
- 6 GB 卡上 fp16 权重 4.25 GB 能挤下（实测峰值 **4.01 GiB**，单图 + 4 句文本
  编码约 1 s）；默认走 int8（峰值 **2.39 GiB**）留出余量，`--fp16` 可切回全精度。
- 分数是"粗粒度语义匹配"：同一张图上"闭合螺旋涡旋"与"带折弯的弧带"只差约
  0.03。细粒度形态判断要靠 Instruct 描述或几何特征，不能只看名次。

## 3. 实测结果（本机，2026-11-19）

输入图 `samples/sample_N0001.png`（440×440 灰度 ASI 全天空图，边缘八边形为相机遮挡）。

Instruct（NF4，`max_new_tokens=200`）：

> 1. 最亮的结构位于画面中央偏右区域，从左下方向右上方斜向延伸……
> 2. 主要走向为从画面左下角向右上角的斜向延伸，整体呈弧形或弯曲状……
> 3. 该亮带在末端（右上角）有轻微的"回折"或"近闭合"趋势……

耗时：加载 8.4 s，推理 18.0 s（10.2 token/s），显存峰值 2.83 GiB。

Embedding（int8，4 句候选）：

| 名次 | 余弦 | 候选描述 |
|---|---|---|
| 1 | +0.4756 | 画面中央有一个闭合的螺旋状极光涡旋。 |
| 2 | +0.4431 | 一条明亮的极光弧带从画面下部中央伸向右上角，中段有明显折弯，末端变宽变亮。 |
| 3 | +0.4131 | 极光带近似水平地横穿天顶，亮度沿走向基本均匀。 |
| 4 | +0.3746 | 夜空中只有均匀的暗背景，没有任何极光结构。 |

## 4. 踩过的坑

- **提示词不锚定领域就会跑偏**。同一个模型、同一张图，只问"用中文描述这张全天空
  极光图像"时，它把圆形视野 + 亮弧认成"内窥镜下的生物组织"。加上"鱼眼镜头对准
  天顶、八边形是相机外壳、亮带是极光"之后回答才正常。看图模型要先给成像背景。
- **数据里的 `.jpg` 其实是 PNG**（magic 为 `89 50 4E 47`）。PIL 按内容解码不受
  影响，但按扩展名判断格式的工具会报错；本目录的 `samples/` 已复制成正确的 `.png`。
- 生成被截断不会报错，只会看到半句话；`--max-new-tokens` 要留够。
- 不要用 bf16：RTX 2060 是 sm_75，bf16 会退化成很慢的路径，统一 fp16。

## 5. 文件

| 文件 | 说明 |
|---|---|
| `启动-看图回答.bat` | **双击运行**：图像问答的图形界面 |
| `启动-比一比描述.bat` | **双击运行**：图像-描述相似度的图形界面 |
| `使用说明.md` | 零基础操作步骤（含截图、常见问题） |
| `app_instruct.py` | 图像问答 GUI（tkinter） |
| `app_embedding.py` | 相似度 GUI（tkinter） |
| `qwen_core.py` | 两个模型的加载与单次推理封装 |
| `instruct_demo.py` | 命令行版单图单问，打印回答/耗时/显存，可 `--json-out` |
| `embedding_demo.py` | 命令行版图像 + 多句文本编码与余弦排序 |
| `build_report.py` | 用两次结果 JSON 生成 `report.html` |
| `report.html` | 图文结果页 |
| `shot_app_instruct.png` / `shot_app_embedding.png` | 两个界面的实拍截图 |
| `result_instruct_fullframe.json` | Instruct 实测结果 |
| `result_instruct.json` | 未加领域上下文的对照（模型误判成内窥镜） |
| `result_embedding.json` | Embedding 实测结果（int8） |
| `result_embedding_fp16.json` | Embedding fp16 对照 |
| `samples/` | demo 用图 |
| `logs/app.log` | 界面出错时的日志 |
