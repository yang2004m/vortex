import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from common import ROOT, LAYER, quant, data, enlarge, groups, capture, patched, save

PROMPT = ('请用中文简短描述这张灰度极光局部图，最多两句。'
          '指出最显眼的亮带形状，以及弯曲位置和暗区与亮带的相对关系。'
          '只写可从图上确认的细节，看不清就写不确定。')


def main():
    raw, blur, v5, _, _ = data()
    path = ROOT/'Qwen3-VL-4B'
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path, local_files_only=True, quantization_config=quant(), device_map='auto',
        dtype=torch.float16, attn_implementation='sdpa').eval()
    layer = model.model.language_model.layers[LAYER]
    messages = [{'role':'user','content':[{'type':'image'},{'type':'text','text':PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    clean, edited = [processor(text=[prompt],images=[enlarge(i.crop(v5))],return_tensors='pt').to(model.device) for i in (raw,blur)]
    assert torch.equal(clean.input_ids,edited.input_ids)
    positions = groups(clean,v5,v5,model)
    assert len(positions['target']) > 0

    def generate(batch):
        output = model.generate(**batch, do_sample=False, max_new_tokens=128,
                                temperature=None, top_p=None, top_k=None)
        new = output[:,batch.input_ids.shape[1]:]
        return {'text':processor.batch_decode(new,skip_special_tokens=True)[0].strip(),'tokens':int(new.shape[1])}

    with torch.inference_mode():
        a, donor = capture(layer,clean,generate,positions)
        b = generate(edited)
        c = patched(layer,edited,generate,positions['target'],donor['target'])
        d = patched(layer,edited,generate,positions['outer'],donor['outer'])
    assert all(x['text'] for x in (a,b,c,d))
    save('captions.json',{'prompt':PROMPT,'clean':a,'blurred':b,'patched':c,'outer':d,
                          'layer':LAYER,'positions':{k:v.tolist() for k,v in positions.items()}})
    print('Captions saved.')


if __name__ == '__main__':
    main()

