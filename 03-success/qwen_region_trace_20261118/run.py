import html
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent
MODEL = ROOT / 'Qwen3-VL-4B'
PROMPT = (
    '这是一张全天空极光相机图像的局部裁剪。请用中文按下面三步描述你实际看到的亮带。'
    '① 路径：选一条最显眼的亮带，从能辨认的一端出发，沿同一条亮带的亮脊逐段追踪。'
    '按经过顺序写出各段在画面中的位置和前进方向，例如“左下 → 中央 → 右上”。'
    '② 转向：找局部弯得最急的位置，分别说进入弯曲前和离开弯曲后的方向。'
    '如果亮带朝它刚经过的一侧弯回、绕过某个暗区或接近原先的路径，请给出位置和走向；'
    '如果方向一直相近或看不清，也请直接说明。'
    '③ 暗缝：检查弯曲处内侧有没有暗缝或暗区，若有，指出它夹在哪两段亮带之间。'
    '看不清的地方标为不确定，不补画被遮住或分不清的部分。不推测物理成因。'
)
SELECTION = {'V': [(1, 0), (3, 0), (4, 0), (5, 0), (7, 0)],
             'N': [(3, 3), (4, 2), (5, 1), (8, 5), (9, 1)]}


def prepare():
    candidates = json.loads((OUT/'candidate_regions.json').read_text(encoding='utf-8'))
    rows = []
    montage = Image.new('RGB', (870, 367), '#20242a')
    draw = ImageDraw.Draw(montage)
    for row_index, (group, choices) in enumerate(SELECTION.items()):
        for i, (frame, candidate) in enumerate(choices, 1):
            selected = candidates[str(frame)]
            box = selected['boxes'][candidate]
            tag = f'{group}{i}'
            filename = f'{tag}.png'
            with Image.open(selected['image']) as source:
                crop = source.convert('RGB').crop(box)
            crop.save(OUT/filename)
            rows.append({'id':tag, 'image_id':selected['image_id'],
                         'source':selected['image'], 'crop_xyxy':box, 'crop':filename})
            x, y = 12 + (i-1)*172, 12 + row_index*179
            draw.text((x, y), f"{tag}  {selected['image_id'].split('_')[-1]}", fill='white')
            montage.paste(ImageOps.contain(crop, (156, 148)), (x, y+20))
    montage.save(OUT/'montage.png')
    return rows


def save_results(rows):
    record = {'model':'Qwen3-VL-4B-Instruct', 'quantization':'NF4', 'prompt':PROMPT,
              'do_sample':False, 'max_new_tokens':320, 'regions':rows}
    (OUT/'results.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
    blocks = []
    for row in rows:
        group = '涡旋（人工确认目标框）' if row['id'].startswith('V') else '非涡旋对照（目视挑选）'
        blocks.append(f'<article><h2>{row["id"]} · {group}</h2>'
                      f'<small>{row["image_id"]} · xyxy {row["crop_xyxy"]}</small>'
                      f'<div><img src="{row["crop"]}" alt="{row["id"]}">'
                      f'<p>{html.escape(row.get("description", ""))}</p></div></article>')
    page = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen3-VL-4B-Instruct 的区域描述</title>
<style>
body{margin:36px auto;padding:0 20px;max-width:900px;font:16px/1.65 system-ui,sans-serif;color:#162535}
article{border-top:1px solid #ccd5db;padding:14px 0}
article div{display:flex;gap:18px;align-items:flex-start;margin-top:10px}
img{width:min(32vw,168px);height:155px;object-fit:contain;background:#181818}
p,h2{margin:0} h2{font-size:18px} article p{white-space:pre-wrap}
blockquote{margin:8px 0 24px;padding:10px 16px;background:#eef3f6}
</style>
<h1>Qwen3-VL-4B-Instruct 的区域描述</h1>
<p>原图来自「真实图片与人工框_150张_20261111」。V 组按人工目标框裁剪。N 组取与目标框不重叠、目视无明显涡旋的区域，未做独立负类标注。输入为原始像素裁剪。每张图单独推理，使用相同提示词，未提供分组。</p>
<h2 style="margin-top:18px">统一提示词</h2>
<blockquote>''' + html.escape(PROMPT) + '</blockquote>' + ''.join(blocks) + '</html>'
    (OUT/'report.html').write_text(page, encoding='utf-8')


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
    messages = [{'role':'user','content':[{'type':'image'},{'type':'text','text':PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    print('Model loaded.', flush=True)
    for row in rows:
        start = time.monotonic()
        with Image.open(OUT/row['crop']) as crop:
            inputs = processor(text=[prompt], images=[crop.convert('RGB')], return_tensors='pt')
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


