import json
import re
import sys
import time
from pathlib import Path
import torch
from PIL import Image, ImageDraw, ImageOps
from transformers import AutoProcessor, AutoModelForImageTextToText, BitsAndBytesConfig

sys.stdout.reconfigure(encoding='utf-8')
OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'qwen_region_contours_20261118'
MODEL = OUT.parent / 'Qwen3-VL-4B'
PROMPT = ('请从这张灰度极光局部图里找出每条能清楚分离的亮带，并沿亮区外边缘按顺时针顺序标记轮廓点。'
          '每条轮廓采样8到16个点，保留凹口和急弯。坐标是0到1000的整数，左上角为[0,0]，右下角为[1000,1000]。'
          '输出JSON，格式为{"contours":[[[x,y],[x,y],[x,y]]]}，每条亮带单独一组，程序会把末点与首点相连。只输出JSON。')


def save_results(rows):
    (OUT/'results.json').write_text(json.dumps({'prompt':PROMPT,'regions':rows},ensure_ascii=False,indent=2),encoding='utf-8')
    sheet = Image.new('RGB',(680,570),'#20242a')
    text = ImageDraw.Draw(sheet)
    for i,row in enumerate(rows):
        answer = row.get('description','')
        match = re.search(r'\{.*\}',answer,re.S)
        try:
            curves = json.loads(match[0])['contours'] if match else []
        except (ValueError,KeyError,TypeError):
            curves = []
        image = Image.open(BASE/row['crop']).convert('RGB')
        draw_image = image.copy()
        valid = []
        for curve in curves if isinstance(curves,list) else []:
            if not isinstance(curve,list) or len(curve)<3:
                continue
            if not all(isinstance(p,list) and len(p)==2 and all(type(k) is int and 0<=k<=1000 for k in p) for p in curve):
                continue
            valid.append([(round(x*(image.width-1)/1000),round(y*(image.height-1)/1000)) for x,y in curve])
        draw = ImageDraw.Draw(draw_image)
        for curve in valid:
            draw.line(curve+[curve[0]],fill='#ffcd43',width=2)
        text.text((8,i*190+5),f'{row["id"]}    Qwen paths: {len(valid)}',fill='white')
        for j,im in enumerate([image,draw_image,Image.open(BASE/f'{row["id"]}_contours.png')]):
            sheet.paste(ImageOps.contain(im,(208,158)),(8+j*225,i*190+24))
    sheet.save(OUT/'comparison.png')


def main():
    rows = [{'id':tag,'crop':f'{tag}.png'} for tag in ('V5','N2','N1')]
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
        with Image.open(BASE/row['crop']) as crop:
            inputs = processor(text=[prompt], images=[crop.convert('RGB')], return_tensors='pt')
        inputs = inputs.to(model.device)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=384, do_sample=False,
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






