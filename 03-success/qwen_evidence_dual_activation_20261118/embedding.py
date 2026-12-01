import json
import sys
import numpy as np
import torch
from PIL import ImageDraw
from transformers import AutoProcessor

from common import OUT, ROOT, LAYER, quant, data, enlarge, groups, capture, patched, save

sys.path.insert(0,str(ROOT/'Qwen3-VL-Embedding-2B'/'scripts'))
from qwen3_vl_embedding import Qwen3VLForEmbedding, Qwen3VLEmbedder

CONDITIONS = {
    'baseline':('blurred','blurred','none'),
    'instruct_only':('patched','blurred','none'),
    'embedding_only':('blurred','blurred','target'),
    'both':('patched','blurred','target'),
    'instruct_outer':('outer','blurred','none'),
    'embedding_outer':('blurred','blurred','outer'),
    'clean_text_only':('clean','blurred','none'),
    'all_clean':('clean','clean','none'),
}


def main():
    raw, blur, v5, gt, proposals = data()
    raw.save(OUT/'frame_original.png')
    blur.save(OUT/'frame_blurred.png')
    captions = json.loads((OUT/'captions.json').read_text(encoding='utf-8'))
    path = ROOT/'Qwen3-VL-Embedding-2B'
    encoder = Qwen3VLEmbedder.__new__(Qwen3VLEmbedder)
    encoder.processor = AutoProcessor.from_pretrained(path, local_files_only=True, padding_side='right')
    encoder.model = Qwen3VLForEmbedding.from_pretrained(
        path, local_files_only=True, quantization_config=quant(), device_map='auto',
        dtype=torch.float16, attn_implementation='sdpa').eval()
    encoder.default_instruction = "Represent the user's input."
    encoder.max_length = 8192
    encoder.min_pixels, encoder.max_pixels = 4096, 262144
    model = encoder.model
    layer = model.language_model.layers[LAYER]

    def batch(entries):
        conversations = [encoder.format_model_input(**entry) for entry in entries]
        return encoder._preprocess_inputs(conversations).to(model.device)

    def project(inputs):
        pool = encoder._pooling_last(model(**inputs,use_cache=False).last_hidden_state,
                                    inputs.attention_mask)
        return torch.nn.functional.normalize(pool.float(),dim=-1)

    case = json.loads((OUT/'case.json').read_text(encoding='utf-8'))
    texts = [case['description'], case['explanation']]
    with torch.inference_mode():
        features = project(batch([{'text':text} for text in texts]))
        reference = features.mean(0)
        results = {k:[] for k in CONDITIONS}
        for p in proposals:
            xb = p['box']
            per_text = {}
            for name in ('blurred','patched','outer','clean'):
                message = captions[name]['text']
                before = batch([{'image':enlarge(blur.crop(xb)),'text':message}])
                gp = groups(before,xb,v5,model)
                base_vector = project(before)
                vectors = {'none':base_vector}
                if name in ('blurred','patched') and gp['target'].numel():
                    source = batch([{'image':enlarge(raw.crop(xb)),'text':message}])
                    assert torch.equal(source.input_ids,before.input_ids)
                    assert torch.equal(source.image_grid_thw,before.image_grid_thw)
                    _, donor = capture(layer,source,project,gp)
                    to_patch = ('target','outer') if name=='blurred' else ('target',)
                    for kind in to_patch:
                        vectors[kind] = patched(layer,before,project,gp[kind],donor[kind])
                if name=='clean':
                    vectors['clean'] = project(batch([{'image':enlarge(raw.crop(xb)),'text':message}]))
                per_text[name] = (vectors,int(gp['target'].numel()))
            for cond,(text,image,mode) in CONDITIONS.items():
                vectors,n = per_text[text]
                vector = vectors.get('clean' if image=='clean' else mode, vectors['none'])
                score = (vector@reference).item()
                delta = torch.linalg.vector_norm(vector-vectors['none']).item()
                results[cond].append(dict(**p,score=score,embedding_l2_delta=delta,
                                          substituted_tokens=n if mode!='none' else 0))
            print(p['proposal_index'],p['id'],[(cond,round(rows[-1]['score'],5)) for cond,rows in results.items()],flush=True)

    oracle = max(proposals,key=lambda p:p['iou'])
    ranked = {cond:sorted(rows,key=lambda p:(-p['score'],p['proposal_index'])) for cond,rows in results.items()}
    summary = {}
    for cond,rows in ranked.items():
        best_rank = next(i for i,r in enumerate(rows,1) if r['id']==oracle['id'])
        first_hit = next((i for i,r in enumerate(rows,1) if r['iou']>=.5),None)
        summary[cond] = {'top1':rows[0], 'best_iou_candidate_rank':best_rank,
                         'first_IoU_ge_0_5_rank':first_hit}
        overlay = raw.copy()
        d = ImageDraw.Draw(overlay)
        d.rectangle(gt,outline='#27e9ce',width=3)
        d.rectangle(rows[0]['box'],outline='#ffba45',width=3)
        overlay.save(OUT/f'{cond}_box.png')
    save('embedding_results.json',{'layer':LAYER,'conditions':CONDITIONS,'reference_text_n':len(texts),
                                    'gt':gt,'proposals':proposals,'oracle':oracle,'summary':summary,'rankings':ranked})
    print('Embedding results saved.',flush=True)


if __name__=='__main__':
    main()


