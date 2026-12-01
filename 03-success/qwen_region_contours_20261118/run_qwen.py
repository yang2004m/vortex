import html
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

sys.stdout.reconfigure(encoding='utf-8')
OUT = Path(__file__).resolve().parent
MODEL = OUT.parent / 'Qwen3-VL-4B'
PROMPT = (
    '图一是灰度极光裁剪，图二是同一裁剪的外轮廓叠图。彩线沿各个分离亮区的外边缘描一圈。'
    '请用中文按轮廓颜色逐条写一句，给出轮廓在画面中的位置、整体形状，以及最显眼的局部凹凸在什么位置。'
    '如果轮廓贴着图框闭合，只观察图框以内随亮区弯曲的边界。'
    '只描述看得清的特征，辨认不了时写不确定。'
)


def save_results(rows):
    result = {'model':'Qwen3-VL-4B-Instruct', 'quantization':'NF4', 'prompt':PROMPT,
              'do_sample':False, 'max_new_tokens':320, 'regions':rows}
    (OUT/'qwen_results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    cards = []
    for row in rows:
        group = '涡旋（人工框）' if row['id'].startswith('V') else '非涡旋对照（目视挑选）'
        limit = ' · 模型输出达到长度上限' if row.get('generated_tokens') == 320 else ''
        cards.append(
            f'<article><h2>{row["id"]} · {group}</h2>'
            f'<small>{row["image_id"]} · {row["contour_count"]} 条外轮廓 · '
            f'{row["edge_count"]} 条触及裁剪边缘{limit}</small>'
            f'<div class="grid"><figure><img src="{row["crop"]}" alt="原裁剪"><figcaption>原裁剪</figcaption></figure>'
            f'<figure><img src="{row["overlay"]}" alt="轮廓叠图"><figcaption>轮廓叠图</figcaption></figure>'
            f'<section><h3>Qwen 原文</h3><p>{html.escape(row.get("description",""))}</p></section></div></article>'
        )
    head = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Qwen 极光亮带外轮廓描述</title>
<style>
body{margin:32px auto;padding:0 18px;max-width:1070px;font:16px/1.65 system-ui,sans-serif;color:#172636}
article{border-top:1px solid #ccd5db;padding:16px 0}
.grid{display:grid;grid-template-columns:repeat(2,150px) minmax(0,1fr);gap:16px;margin-top:10px}
img{width:100%;height:150px;object-fit:contain;background:#191919}
figure,p,h2,h3{margin:0} h2{font-size:18px} h3,figcaption{font-size:14px} article p{white-space:pre-wrap}
blockquote{margin:8px 0 22px;padding:10px 16px;background:#eef3f6}
@media(max-width:680px){.grid{grid-template-columns:repeat(2,minmax(0,1fr))}.grid section{grid-column:1/-1}}
</style>
<h1>Qwen 极光亮带外轮廓描述</h1>
<p>同一组 10 张裁剪。Qwen3-VL-4B-Instruct 每次同时看原裁剪和轮廓叠图。输出保留模型原文。轮廓数量和是否触及图框由提取程序记录。</p>
<h2>统一提示词</h2><blockquote>'''
    (OUT/'qwen_report.html').write_text(head + html.escape(PROMPT) + '</blockquote>' + ''.join(cards) + '</html>', encoding='utf-8')


def main():
    paths = json.loads((OUT/'paths.json').read_text(encoding='utf-8'))
    rows = [{'id':x['id'], 'image_id':x['image_id'], 'crop_xyxy':x['crop_xyxy'],
             'crop':f'{x["id"]}.png', 'overlay':f'{x["id"]}_contours.png',
             'contour_count':len(x['contours']),
             'edge_count':sum(c['touches_crop_edge'] for c in x['contours'])} for x in paths]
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





