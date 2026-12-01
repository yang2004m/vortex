import html
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

from extract import BASE, OUT, prepare

sys.stdout.reconfigure(encoding='utf-8')
MODEL = OUT.parent / 'Qwen3-VL-4B'
PROMPT = (
    '两张图是同一个极光局部。图一是原图，图二的青色线是自动提取的亮带中心线。'
    '先看图二中和原图亮带对得上的最长青线，在心里从一端沿线走到另一端。'
    '用两句中文回答。第一句写这条线的起点、主要转向处和终点，对应图中的相对位置。'
    '第二句说最有辨识度的局部曲线形状，以及它位于哪里。'
    '如果某段青线与图一亮带对不上，或有分支导致接续看不清，写明该处不确定。'
    '形态以图中可见证据为准。'
)


def save_results(rows):
    record = {'model':'Qwen3-VL-4B-Instruct', 'quantization':'NF4', 'prompt':PROMPT,
              'do_sample':False, 'max_new_tokens':320, 'regions':rows}
    (OUT/'results.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    blocks = []
    for row in rows:
        group = '涡旋框' if row['id'].startswith('V') else '非涡旋对照'
        blocks.append(
            f'<article><h2>{row["id"]} · {group}</h2><small>{row["image_id"]} · xyxy {row["crop_xyxy"]}</small>'
            f'<div class="layout"><figure><img src="{row["crop"]}" alt="原裁剪"><figcaption>原裁剪</figcaption></figure>'
            f'<figure><img src="{row["overlay"]}" alt="中心线叠图"><figcaption>中心线叠图</figcaption></figure>'
            f'<section><h3>上一轮，仅原图</h3><p>{html.escape(row["baseline"])}</p></section>'
            f'<section><h3>本轮，原图与中心线</h3><p>{html.escape(row.get("description",""))}</p></section></div></article>'
        )
    head = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen 亮带中心线辅助描述</title><style>
body{margin:36px auto;padding:0 20px;max-width:1220px;font:16px/1.65 system-ui,sans-serif;color:#172636}
article{border-top:1px solid #ccd5db;padding:16px 0}
.layout{display:grid;grid-template-columns:repeat(2,132px) repeat(2,minmax(0,1fr));gap:16px;margin-top:10px}
img{width:100%;height:132px;object-fit:contain;background:#191919}
figure,p,h2,h3{margin:0} h2{font-size:18px} h3,figcaption{font-size:14px} article p{white-space:pre-wrap}
blockquote{margin:8px 0 20px;padding:10px 16px;background:#eef3f6}
@media(max-width:760px){.layout{grid-template-columns:repeat(2,minmax(0,1fr))}}
</style><h1>Qwen 亮带中心线辅助描述</h1>
<p>10 张原裁剪与上一轮一致。本轮使用局部对比度与灰度阈值分割亮区，再做细化得到青色中心线。自动细化可能产生短分支、粘连或断裂。Qwen3-VL-4B-Instruct 每次同时看一张原裁剪和对应叠图。</p>
<h2>提示词</h2><blockquote>'''
    (OUT/'comparison.html').write_text(head + html.escape(PROMPT) + '</blockquote>' + ''.join(blocks) + '</html>', encoding='utf-8')


def main():
    rows = prepare()
    save_results(rows)
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                               bnb_4bit_compute_dtype=torch.float16,
                               bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, quantization_config=quant, device_map='auto',
        dtype=torch.float16, attn_implementation='sdpa', local_files_only=True).eval()
    messages = [{'role':'user','content':[{'type':'image'},{'type':'image'},{'type':'text','text':PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print('Model loaded.', flush=True)
    for row in rows:
        start = time.monotonic()
        with Image.open(OUT/row['crop']) as crop, Image.open(OUT/row['overlay']) as overlay:
            inputs = processor(text=[prompt], images=[crop.convert('RGB'), overlay.convert('RGB')], return_tensors='pt')
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=320, do_sample=False,
                                    temperature=None, top_k=None, top_p=None)
        new_tokens = output[:, inputs['input_ids'].shape[1]:]
        response = processor.batch_decode(new_tokens, skip_special_tokens=True)[0].strip()
        if not response:
            raise RuntimeError(f'Empty response for {row["id"]}')
        row['description'] = response
        row['generated_tokens'] = int(new_tokens.shape[1])
        row['seconds'] = round(time.monotonic()-start, 2)
        save_results(rows)
        print(row['id'], row['seconds'], response, flush=True)


if __name__ == '__main__':
    main()



