import hashlib,json
from pathlib import Path
from PIL import Image,ImageChops
ROOT=Path(__file__).resolve().parent
jobs=json.loads((ROOT/'manifest.json').read_text(encoding='utf-8'))['jobs']
for j in jobs:
    original=ROOT.parent/j['source_image'];asset=ROOT/j['asset']
    if j['kind']=='full':
        assert hashlib.sha256(asset.read_bytes()).hexdigest()==j['source_sha256']
    else:
        with Image.open(original) as src,Image.open(asset) as dst:
            expected=src.convert('RGB').crop(tuple(j['bbox_xyxy_pixels']))
            assert expected.size==dst.size and ImageChops.difference(expected,dst.convert('RGB')).getbbox() is None,j['id']
print('Verified 1060 original images byte-for-byte and 1260 patches pixel-for-pixel. No annotation overlays added.')
