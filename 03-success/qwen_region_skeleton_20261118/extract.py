import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, skeletonize

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'qwen_region_observe_20261118'


def centerline(image):
    gray = np.asarray(image.convert('L'), dtype=np.float32)
    smooth = ndi.gaussian_filter(gray, 1.5)
    contrast = smooth - ndi.gaussian_filter(smooth, max(6, min(gray.shape)*0.16))
    threshold = threshold_otsu(smooth)
    mask = (smooth >= threshold) & (contrast >= 0.02 * np.ptp(smooth))
    mask = ndi.binary_closing(mask | False, iterations=2, border_value=0) | mask
    mask = remove_small_objects(mask, min_size=max(12, int(gray.size*0.003)))
    return skeletonize(mask)


def prepare():
    rows = json.loads((BASE/'results.json').read_text(encoding='utf-8'))['regions']
    montage = Image.new('RGB', (870, 362), '#20242a')
    draw = ImageDraw.Draw(montage)
    for i, row in enumerate(rows):
        image = Image.open(BASE/row['crop']).convert('RGB')
        image.save(OUT/row['crop'])
        skeleton = centerline(image)
        assert skeleton.any(), row['id']
        highlight = ndi.binary_dilation(skeleton, iterations=1)
        overlay = np.asarray(image).copy()
        overlay[highlight] = (0, 247, 219)
        row['overlay'] = f'{row["id"]}_overlay.png'
        row['baseline'] = row.pop('description')
        row.pop('generated_tokens')
        row.pop('seconds')
        overlay = Image.fromarray(overlay)
        overlay.save(OUT/row['overlay'])
        x, y = 12 + i%5*172, 12 + i//5*179
        draw.text((x,y), row['id'], fill='white')
        montage.paste(ImageOps.contain(overlay,(154,147)),(x,y+20))
    montage.save(OUT/'skeletons.png')
    return rows


if __name__ == '__main__':
    prepare()
