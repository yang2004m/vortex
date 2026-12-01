import html
import json
import random
import re
import sys
import time
from pathlib import Path

from PIL import Image

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
INSTRUCT = "Qwen3-VL-4B-Instruct"
EMBEDDING = "Qwen3-VL-Embedding-2B"
PROMPT = """这是单帧全天空极光相机原图。观察整幅图后输出一行中文 JSON，字段严格如下：
{"description":"用1至2句描述主要极光亮区的位置、明暗分布和形态","direction":"用1至2句描述亮带在画面中沿哪些位置延展、哪里转折","vortex":"有、无、不确定三选一","boxes":[]}
涡旋需要可见亮带围绕一个局部中心明显卷绕。单纯弧形、发夹形、圆形视场外缘都不构成充分依据；看不清时选不确定。判为有时，boxes 写每个涡旋的紧凑外接矩形 [x1,y1,x2,y2]，整数归一化到0–1000，原点左上，x向右、y向下。判为无或不确定时 boxes 写 []。
走向仅描述静态图像中亮带的空间延展，用画面方位，不推断运动方向或地理方位。没有清晰主轴时直说。只输出 JSON。"""


def selection():
    catalog = ROOT / "data/杨卓强审核/output_evidence_v2/train/002"
    original = ROOT / "data/杨卓强审核/image/train/002"
    eligible = sorted(p for p in original.glob("*.jpg") if (catalog / f"{p.stem}.json").is_file())
    if len(eligible) < 10:
        raise RuntimeError(f"Only {len(eligible)} eligible originals")
    rng = random.Random(42)
    return [rng.choice(eligible[len(eligible)*i//10:len(eligible)*(i+1)//10])
            for i in range(10)], len(eligible)


def parse(raw, w, h):
    obj = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
    for key in ("description", "direction"):
        if not isinstance(obj[key], str) or not obj[key].strip():
            raise ValueError(f"Invalid {key}")
    vortex = obj["vortex"]
    if vortex not in ("有", "无", "不确定"):
        raise ValueError(f"Invalid vortex: {vortex}")
    boxes = obj["boxes"]
    if len(boxes) == 4 and all(isinstance(v, (int, float)) for v in boxes):
        boxes = [boxes]
    box_pixels = []
    if vortex == "有":
        for x1, y1, x2, y2 in boxes:
            if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
                raise ValueError(f"Invalid box {(x1, y1, x2, y2)}")
            box_pixels.append([round(x1*(w-1)/1000), round(y1*(h-1)/1000),
                               round(x2*(w-1)/1000), round(y2*(h-1)/1000)])
        if not box_pixels:
            raise ValueError("Positive result without a box")
    return {"description": obj["description"].strip(), "direction": obj["direction"].strip(),
            "vortex": vortex, "boxes_1000": boxes if vortex == "有" else [],
            "boxes_xyxy_pixels": box_pixels}


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def instruct():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    paths, count = selection()
    record = {"instruct_model": INSTRUCT, "quantization": "NF4", "prompt": PROMPT,
              "eligible_originals": count, "seed": 42, "rows": []}
    dest = OUT / "instruct.json"
    if dest.exists():
        record = json.loads(dest.read_text(encoding="utf-8"))
    print("Loading instruct model", flush=True)
    model_path = ROOT / "Qwen3-VL-4B"
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                              bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, quantization_config=quant, device_map="auto", dtype=torch.float16,
        attn_implementation="sdpa", local_files_only=True).eval()
    print("Instruct ready", flush=True)
    for index, path in enumerate(paths, 1):
        if any(row["image"] == str(path) for row in record["rows"]):
            continue
        start = time.monotonic()
        with Image.open(path) as opened:
            image = opened.convert("RGB")
        attempts = []
        for retry in range(2):
            prompt = PROMPT if not retry else PROMPT + '\n检查 JSON 语法和 boxes 字段，确保只输出指定的对象。'
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            formatted = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[formatted], images=[image], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=360, do_sample=False,
                                           temperature=None, top_k=None, top_p=None)
            response = processor.decode(generated[0, inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()
            attempts.append(response)
            try:
                parsed = parse(response, *image.size)
                break
            except (TypeError, KeyError, ValueError) as err:
                print(f"Parse attempt failed: {path.name}: {err}: {response}", flush=True)
        else:
            raise RuntimeError(f"Unable to parse {path.name}")
        row = {"index": index, "image": str(path), "size_wh": list(image.size), **parsed,
               "raw_responses": attempts}
        row["embedding_text"] = row["description"] + "\n" + row["direction"]
        record["rows"].append(row)
        save(dest, record)
        print(index, path.name, parsed, round(time.monotonic()-start, 1), flush=True)


def embed():
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT / EMBEDDING / "scripts"))
    from qwen3_vl_embedding import Qwen3VLEmbedder

    record = json.loads((OUT / "instruct.json").read_text(encoding="utf-8"))
    assert len(record["rows"]) == 10
    print("Loading embedding model", flush=True)
    model = Qwen3VLEmbedder(str(ROOT / EMBEDDING), torch_dtype=torch.float16,
                            attn_implementation="sdpa", local_files_only=True)
    record["embedding_model"] = EMBEDDING
    record["embedding_dtype"] = "float16"
    record["embedding_instruction"] = model.default_instruction
    for row in record["rows"]:
        with Image.open(row["image"]) as opened:
            image = opened.convert("RGB")
        with torch.inference_mode():
            a = model.process([{"image": image}], normalize=True)[0].float().cpu().numpy()
            b = model.process([{"text": row["embedding_text"]}], normalize=True)[0].float().cpu().numpy()
        score = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        assert np.isfinite(score) and -1.000001 <= score <= 1.000001
        row["cosine_similarity"] = score
        row["embedding_dimension"] = len(a)
        print(row["index"], Path(row["image"]).name, score, flush=True)
    save(OUT / "results.json", record)


def report():
    record = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    from base64 import b64encode
    esc = html.escape
    cards = []
    for row in record["rows"]:
        path = Path(row["image"])
        w, h = row["size_wh"]
        src = "data:image/jpeg;base64," + b64encode(path.read_bytes()).decode("ascii")
        boxes = row["boxes_xyxy_pixels"]
        marks = "".join(
            f'<span style="left:{x1/w:.6%};top:{y1/h:.6%};width:{(x2-x1)/w:.6%};height:{(y2-y1)/h:.6%}"></span>'
            for x1, y1, x2, y2 in boxes)
        view = f'<figure><img src="{src}" width="{w}" height="{h}" alt="原图"><figcaption>原图</figcaption></figure>'
        if marks:
            view += f'<figure><div class="boxed"><img src="{src}" width="{w}" height="{h}" alt="涡旋框">{marks}</div><figcaption>模型涡旋框</figcaption></figure>'
        cards.append(f"""
<article><header><h2>{row['index']:02d}　{esc(path.name)}</h2>
<div><small>图文余弦相似度</small> <strong>{row['cosine_similarity']:.6f}</strong></div></header>
<div class="grid"><div class="images">{view}</div><div>
<dl><dt>图像描述</dt><dd>{esc(row['description'])}</dd>
<dt>极光走向</dt><dd>{esc(row['direction'])}</dd>
<dt>涡旋</dt><dd>{esc(row['vortex'])}</dd>
<dt>涡旋框（原图像素 xyxy）</dt><dd><code>{esc(str(boxes))}</code></dd></dl>
<details><summary>查看 Embedding 输入文字</summary><p>{esc(row['embedding_text'])}</p></details>
</div></div></article>""")
    (OUT / "report.html").write_text("""<!DOCTYPE html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>002 极光图文对照</title>
<style>
body{max-width:1130px;margin:32px auto;padding:0 20px;background:#f4f7f8;color:#192c3a;font:16px/1.6 system-ui,sans-serif}
h1{font-size:30px} article{background:white;border:1px solid #d5e0e4;border-radius:12px;margin:16px 0;padding:18px}
header{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:8px;margin-bottom:12px}
h2{font-size:18px;margin:0} strong{font-size:22px;color:#00665f;font-variant-numeric:tabular-nums}
.grid{display:grid;grid-template-columns:minmax(240px,440px) minmax(240px,1fr);gap:20px}
.images{display:flex;align-items:flex-start;gap:12px} figure{margin:0;flex:1;min-width:0}
img{display:block;width:100%;height:auto;border-radius:4px} figcaption{font-size:13px;color:#415566}
.boxed{position:relative}.boxed span{box-sizing:border-box;position:absolute;border:2px solid #ffb84e}
dl{margin:0}dt{font-weight:650}dd{margin:0 0 10px}details p{white-space:pre-wrap}
@media(max-width:650px){.grid{grid-template-columns:1fr}}
</style>
<h1>002 极光图文对照</h1>
<p>按文件名排序后分成十段，每段固定种子 42 随机抽取一张，共 10 张整幅原图。</p>
<p>Qwen3-VL-4B-Instruct（NF4）生成描述、走向和涡旋判断。Qwen3-VL-Embedding-2B（FP16）分别编码原图和合并文本，计算两向量余弦。走向指单帧画面中的亮带延展，涡旋框为模型预测。像素原点在左上，x 向右，y 向下。</p>
""" + "".join(cards) + "</html>", encoding="utf-8")


if __name__ == "__main__":
    {"instruct": instruct, "embed": embed, "report": report}[sys.argv[1]]()

