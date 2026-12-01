import html
import json
from pathlib import Path

import numpy as np
from PIL import Image

out = Path('qwen_region_skeleton_20261118')
base = Path('qwen_region_observe_20261118')
rows = json.loads((out / 'results.json').read_text(encoding='utf-8'))['regions']
page = (out / 'comparison.html').read_text(encoding='utf-8')
assert len(rows) == 10
for row in rows:
    assert (base/row['crop']).read_bytes() == (out/row['crop']).read_bytes()
    raw, overlay = [np.asarray(Image.open(out/row[key])) for key in ('crop','overlay')]
    assert raw.shape == overlay.shape
    marked = np.all(overlay == (0,247,219), axis=-1)
    assert marked.any() and np.array_equal(raw[~marked], overlay[~marked])
    assert row['description'] and row['generated_tokens'] < 320
    assert html.escape(row['description']) in page
print('Verified all 10 crop/overlay pairs and responses.')
