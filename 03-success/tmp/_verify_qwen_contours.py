import html
import json
from pathlib import Path
from PIL import Image

out = Path('qwen_region_contours_20261118')
base = Path('qwen_region_observe_20261118')
paths = json.loads((out/'paths.json').read_text(encoding='utf-8'))
responses = json.loads((out/'qwen_results.json').read_text(encoding='utf-8'))
page = (out/'qwen_report.html').read_text(encoding='utf-8')
assert len(paths) == len(responses['regions']) == 10
for p, r in zip(paths, responses['regions'], strict=True):
    assert p['id'] == r['id']
    assert r['contour_count'] == len(p['contours'])
    assert (out/r['crop']).read_bytes() == (base/r['crop']).read_bytes()
    with Image.open(out/r['overlay']) as im, Image.open(out/r['crop']) as raw:
        assert im.size == raw.size
    assert r['description'] and 0 < r['generated_tokens'] <= responses['max_new_tokens']
    assert html.escape(r['description']) in page
    print(r['id'], r['contour_count'], r['description'])

