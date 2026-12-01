import json,re
from pathlib import Path
import numpy as np
import torch
from PIL import Image
ROOT=Path(__file__).resolve().parent
AUDIT=Path('/root/autodl-tmp/qwen/aurora_audit_20261118')
OUT=ROOT/'new_probes';OUT.mkdir(exist_ok=True)
INSTRUCT='/root/autodl-tmp/qwen/models/Qwen3-VL-8B-Instruct'
EMBED='/root/autodl-tmp/qwen/models/Qwen3-VL-Embedding-2B'
def save(name,obj):
    def numpy_value(value):
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,np.ndarray):return value.tolist()
        raise TypeError(type(value).__name__)
    text=json.dumps(obj,ensure_ascii=False,indent=2,default=numpy_value)
    temp=OUT/(name+'.tmp');temp.write_text(text,encoding='utf-8');temp.replace(OUT/name)
def dataset():
    path=OUT/'dataset.json'
    if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    data=json.loads((AUDIT/'results.json').read_text(encoding='utf-8'));rows=[]
    for r in data['rows']:
        if r['kind']!='patch':continue
        day=re.search(r'N(\d{8})G',r['id']).group(1)
        rows.append(dict(id=r['id'],image_key=r['image_key'],day=day,group=r['group'],asset=str(AUDIT/r['asset']),description=r['reference_description'],explanation=r['reference_explanation'],caption=r['generated_text'],bbox=r['bbox_xyxy_pixels'],relation_proxy=int(bool(re.search(r'回|返回|折返|内弯|内卷',r['reference_description'])))))
    days=sorted({r['day'] for r in rows});rng=np.random.default_rng(20261118);rng.shuffle(days)
    n=len(days);splits={d:('train' if i<int(n*.7) else 'val' if i<int(n*.85) else 'test') for i,d in enumerate(days)}
    for r in rows:r['split']=splits[r['day']]
    save('dataset.json',rows)
    save('protocol.json',{'seed':20261118,'n_regions':len(rows),'n_days':n,'split_counts':{s:sum(r['split']==s for r in rows) for s in ['train','val','test']},'proxy_labels':'Description keyword presence (return/fold/inward bend), NOT human-confirmed vortex labels.','task':'Executable exploratory validations of five proposals; not complete publication experiments.','limitations':['No independently traced contour ground truth','No independently verified counterfactual relation pairs','JSON boxes are region proposals, not exhaustive expert vortex instances','Eight-billion Instruct replaces the four-billion model named in the proposals; all new probes use the same 8B model.'],'date_splits':splits})
    return rows
def image(path):
    with Image.open(path) as im:return im.convert('RGB')
def messages(im,prompt):return [{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':prompt}]}]
def load_instruct():
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    model=Qwen3VLForConditionalGeneration.from_pretrained(INSTRUCT,dtype=torch.bfloat16,device_map='cuda',attn_implementation='sdpa').eval()
    processor=AutoProcessor.from_pretrained(INSTRUCT,min_pixels=4096,max_pixels=512*512,padding_side='left')
    return model,processor
def batch_inputs(processor,images,prompts):
    return processor.apply_chat_template([messages(im,p) for im,p in zip(images,prompts)],tokenize=True,add_generation_prompt=True,padding=True,return_dict=True,return_tensors='pt').to('cuda')
def language_layers(model):return model.model.language_model.layers
def load_embedder():
    import sys
    sys.path.insert(0,EMBED)
    from scripts.qwen3_vl_embedding import Qwen3VLEmbedder
    return Qwen3VLEmbedder(model_name_or_path=EMBED,torch_dtype=torch.bfloat16,attn_implementation='sdpa',max_length=8192,max_pixels=512*512)
def encode(model,items,batch=32):
    out=[]
    with torch.inference_mode():
        for start in range(0,len(items),batch):out.append(model.process(items[start:start+batch]).float().cpu().numpy())
    a=np.concatenate(out);return a/np.maximum(np.linalg.norm(a,axis=1,keepdims=True),1e-8)
