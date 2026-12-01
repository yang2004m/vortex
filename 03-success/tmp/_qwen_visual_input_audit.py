import hashlib
import json
from pathlib import Path

from PIL import Image
from transformers import AutoProcessor

root = Path.cwd()
out = root / 'qwen_region_observe_20261118'
record = json.loads((out / 'results.json').read_text(encoding='utf-8'))
model_dir = root / 'Qwen3-VL-4B'
processor = AutoProcessor.from_pretrained(model_dir, local_files_only=True)
image_token = json.loads((model_dir / 'config.json').read_text(encoding='utf-8'))['image_token_id']
message = [{'role':'user','content':[{'type':'image'},{'type':'text','text':record['prompt']}]}]
prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
fingerprints = set()
for row in record['regions']:
    with Image.open(out / row['crop']) as image:
        inputs = processor(text=[prompt],images=[image.convert('RGB')],return_tensors='pt')
    count = int((inputs['input_ids'] == image_token).sum())
    assert count > 0
    pixels = inputs['pixel_values']
    fingerprints.add(hashlib.sha256(pixels.numpy().tobytes()).hexdigest())
    print(row['id'], count, tuple(inputs['image_grid_thw'][0].tolist()))
assert len(fingerprints) == 10
