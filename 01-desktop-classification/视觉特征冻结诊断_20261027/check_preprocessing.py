"""CPU-only equivalence check: visual-only processor vs B's full MD prompt processor."""
from pathlib import Path
import os,sys,json,hashlib
sys.stdout.reconfigure(encoding='utf-8')
R=Path(__file__).resolve().parent
B=Path('D:/classification/MD知识单组B1200步实验_20261026')
M=Path('D:/classification/教师接口试测_20261023/assets/qwen3_vl_4b')
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(R/'cache'),TOKENIZERS_PARALLELISM='false')
import torch
from transformers import AutoProcessor
from PIL import Image
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
proc=AutoProcessor.from_pretrained(str(M),min_pixels=50176,max_pixels=200704,local_files_only=True,trust_remote_code=False)
proc.image_processor.min_pixels=50176;proc.image_processor.max_pixels=200704
proc.image_processor.size={'shortest_edge':50176,'longest_edge':200704}
prompt=read(B/'data/prompts.json')['prompts']['B_knowledge']
text=proc.apply_chat_template([dict(role='user',content=[dict(type='image'),dict(type='text',text=prompt)])],tokenize=False,add_generation_prompt=True)
records={r['id']:r for r in read(R/'images.json')};checks=[]
for r in read(B/'review/pilot_visual_cases.json')['records']:
    ident=r['id'];im=Image.open(B/records[ident]['path']).convert('RGB')
    full=proc(text=[text],images=[im],return_tensors='pt');visual=proc.image_processor(images=[im],return_tensors='pt')
    assert torch.equal(full['pixel_values'],visual['pixel_values']) and torch.equal(full['image_grid_thw'],visual['image_grid_thw'])
    checks.append(dict(image_id=ident,exact_pixel_equality=True,exact_grid_equality=True,
        pixel_sha256=hashlib.sha256(full['pixel_values'].contiguous().numpy().tobytes()).hexdigest()))
out=dict(state='PASS',CPU_preprocessing_comparisons=4,Qwen_model_loads=0,GPU_forwards=0,optimizer_updates=0,checks=checks)
(R/'preprocessing_equivalence.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(out,ensure_ascii=False))
