from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy.ndimage import gaussian_filter
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'qwen_region_contours_refined_20261118'
MODEL = OUT.parent / 'Qwen3-VL-4B'
LAYERS = [0, 3, 8, 16, 24, 32, 35]
PROMPT = ('第一张图是候选 A，第二张图是候选 B。'
          '哪一个更符合可见的涡旋极光形态：亮带出现局部回卷或绕过内侧暗区？'
          '必须二选一，只输出大写英文字母 A 或 B。')


def radius(x, y):
    return ((x - .45) / .30)**2 + ((y - .62) / .31)**2


def experiment_images():
    clean = Image.open(BASE/'V5.png').convert('RGB')
    arc = Image.open(BASE/'N2.png').convert('RGB')
    raw = np.asarray(clean.convert('L'), dtype=np.float32)
    y, x = np.mgrid[:raw.shape[0], :raw.shape[1]]
    r = radius((x+.5)/raw.shape[1], (y+.5)/raw.shape[0])
    soft = np.clip((1.3-r)/.60, 0, 1)
    soft = soft**2 * (3-2*soft)
    blurred = gaussian_filter(raw, 12)
    brightness_delta = np.sum(soft*(raw-blurred))/soft.sum()
    edited = raw + soft*(blurred + brightness_delta - raw)
    dim = raw - 20*soft
    def pil(array):
        return Image.fromarray(np.clip(array,0,255).astype(np.uint8)).convert('RGB')
    clean.save(OUT/'V5_clean.png')
    arc.save(OUT/'N2.png')
    pil(edited).save(OUT/'V5_blurred.png')
    pil(dim).save(OUT/'V5_dim.png')
    sheet = Image.new('RGB',(930,247),'#20242a')
    draw = ImageDraw.Draw(sheet)
    for i,(name,img) in enumerate([('V5 original',clean),('V5 local blur',pil(edited)),
                                  ('V5 local dimming',pil(dim)),('N2 comparator',arc)]):
        x = 8+i*232
        draw.text((x,10),name,fill='white')
        sheet.paste(ImageOps.contain(img,(212,212)),(x,28))
    sheet.save(OUT/'inputs.png')
    return clean, pil(edited), pil(dim), arc


def token_groups(inputs, index, image_id, merge):
    sizes = [(int(h)//merge,int(w)//merge) for t,h,w in inputs['image_grid_thw'].tolist()]
    positions = (inputs['input_ids'][0] == image_id).nonzero().flatten()
    height, width = sizes[index]
    offset = sum(h*w for h,w in sizes[:index])
    assert positions.numel() == sum(h*w for h,w in sizes)
    positions = positions[offset:offset+height*width]
    yy,xx = np.mgrid[:height,:width]
    r = radius((xx+.5)/width,(yy+.5)/height).flatten()
    target = np.flatnonzero(r <= 1)
    other = np.argsort(-r)[:len(target)]
    assert len(target) and not np.intersect1d(target,other).size
    return {'target':positions[target].tolist(),'other':positions[other].tolist()}, [height,width]


def main():
    clean, blurred, dim, arc = experiment_images()
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL, quantization_config=cfg, device_map='auto', dtype=torch.float16,
        attn_implementation='sdpa', local_files_only=True).eval()
    decoder = model.model.language_model.layers
    ids = {letter: processor.tokenizer.encode(letter,add_special_tokens=False) for letter in 'AB'}
    assert all(len(v)==1 for v in ids.values()), ids
    messages = [{'role':'user','content':[{'type':'image'},{'type':'image'},{'type':'text','text':PROMPT}]}]
    prompt = processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
    results = {'model':'Qwen3-VL-4B-Instruct NF4','prompt':PROMPT,'layer_indexing':'zero_based_decoder_layer_input',
               'target_ellipse_normalized':{'cx':.45,'cy':.62,'rx':.30,'ry':.31},'orders':{}}

    def run(batch, v_letter):
        output = model(**batch,use_cache=False,logits_to_keep=1).logits[0,-1].float()
        a,b = (float(output[ids[k][0]]) for k in 'AB')
        info = {'A_logit':a,'B_logit':b,'v5_margin':a-b if v_letter=='A' else b-a,
                'unconstrained_top_token':processor.tokenizer.decode([int(output.argmax())])}
        return info

    print('Model ready',flush=True)
    with torch.inference_mode():
        for v_letter in 'AB':
            index = int(v_letter=='B')
            batches = {}
            for name,image in [('clean',clean),('blurred',blurred),('dimmed',dim)]:
                pair = [image,arc] if index==0 else [arc,image]
                batches[name] = processor(text=[prompt],images=pair,return_tensors='pt').to(model.device)
                assert torch.equal(batches[name]['input_ids'],batches['clean']['input_ids'])
            groups, grid = token_groups(batches['clean'],index,model.config.image_token_id,
                                        model.config.vision_config.spatial_merge_size)
            pos = {k:torch.tensor(v,device=model.device) for k,v in groups.items()}
            cached = {}
            base_scores = {}
            for name,batch in batches.items():
                cached[name] = {}
                hooks = []
                for layer in LAYERS:
                    def capture(module,args,layer=layer,name=name):
                        cached[name][layer] = {k:args[0][:, ix].clone() for k,ix in pos.items()}
                    hooks.append(decoder[layer].register_forward_pre_hook(capture))
                try:
                    base_scores[name] = run(batch,v_letter)
                finally:
                    for hook in hooks:
                        hook.remove()
            order = {'baseline':base_scores,'image_grid':grid,'positions':groups,'patches':[]}
            results['orders'][v_letter] = order
            print(v_letter, 'baseline',base_scores, 'grid',grid,'n_target',len(pos['target']),flush=True)
            for layer in LAYERS:
                for receiver,donor in [('blurred','clean'),('clean','blurred')]:
                    for group,ix in pos.items():
                        def patch(module,args):
                            states = args[0].clone()
                            states[:,ix] = cached[donor][layer][group]
                            return (states,*args[1:])
                        hook = decoder[layer].register_forward_pre_hook(patch)
                        try:
                            score = run(batches[receiver],v_letter)
                        finally:
                            hook.remove()
                        order['patches'].append({'layer':layer,'donor':donor,'receiver':receiver,'group':group,
                                                 'delta_margin':score['v5_margin']-base_scores[receiver]['v5_margin'],
                                                 **score})
                print(v_letter, layer, [(p['receiver'],p['group'],round(p['delta_margin'],3))
                                        for p in order['patches'][-4:]],flush=True)
                (OUT/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
