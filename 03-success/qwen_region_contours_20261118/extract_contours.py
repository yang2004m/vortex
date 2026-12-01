import html
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects

OUT = Path(__file__).resolve().parent
BASE = OUT.parent / 'qwen_region_observe_20261118'
COLORS = [(40, 250, 222), (255, 183, 72), (230, 142, 255), (154, 241, 101)]


def contours(image):
    gray = np.asarray(image.convert('L'), dtype=np.float32)
    smooth = ndi.gaussian_filter(gray, 1.4)
    bg = ndi.gaussian_filter(smooth, max(6, min(gray.shape)*0.16))
    mask = (smooth >= threshold_otsu(smooth)) & (smooth-bg >= 0.018*np.ptp(smooth))
    padded = np.pad(mask, 3, mode='edge')
    mask = ndi.binary_closing(padded, iterations=2)[3:-3, 3:-3]
    mask = remove_small_objects(mask, min_size=max(18, int(gray.size*0.004)), connectivity=1)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    curves = []
    for idx in sorted(range(1, len(stats)), key=lambda i: -stats[i, cv2.CC_STAT_AREA]):
        component = (labels == idx).astype(np.uint8)
        borders, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if len(borders) != 1:
            raise ValueError(f'Expected one external contour, got {len(borders)}')
        edge = cv2.approxPolyDP(borders[0], 0.55, True).reshape(-1, 2)
        if len(edge) < 3:
            continue
        x, y, w, h, area = map(int, stats[idx])
        edge_touch = x == 0 or y == 0 or x+w == image.width or y+h == image.height
        points = edge.tolist()
        curves.append({'area_pixels':area, 'touches_crop_edge':edge_touch, 'xy':points+[points[0]]})
    return curves


def main():
    source_rows = json.loads((BASE/'results.json').read_text(encoding='utf-8'))['regions']
    montage = Image.new('RGB', (870, 362), '#20242a')
    sheet = ImageDraw.Draw(montage)
    rows, cards = [], []
    for i, source in enumerate(source_rows):
        tag = source['id']
        with Image.open(BASE/source['crop']) as raw:
            image = raw.convert('RGB')
        curves = contours(image)
        assert curves and all(c['xy'][0] == c['xy'][-1] for c in curves), tag
        overlay = image.copy()
        draw = ImageDraw.Draw(overlay)
        for j, curve in enumerate(curves):
            draw.line(list(map(tuple, curve['xy'])), fill=COLORS[j % len(COLORS)], width=1)
        raw_name, overlay_name = f'{tag}.png', f'{tag}_contours.png'
        image.save(OUT/raw_name)
        overlay.save(OUT/overlay_name)
        x, y = 12+i%5*172, 12+i//5*179
        sheet.text((x,y), f'{tag}   {len(curves)}', fill='white')
        montage.paste(ImageOps.contain(overlay,(154,147)),(x,y+20))
        rows.append({k:source[k] for k in ('id','image_id','crop_xyxy')}
                    | {'contours':curves})
        edge_count = sum(c['touches_crop_edge'] for c in curves)
        cards.append(f'<article><h2>{tag} · {html.escape(source["image_id"])}</h2>'
                     f'<p>{len(curves)} 条外轮廓，其中 {edge_count} 条触及裁剪边缘</p>'
                     f'<div><figure><img src="{raw_name}" alt="原裁剪"><figcaption>原裁剪</figcaption></figure>'
                     f'<figure><img src="{overlay_name}" alt="外轮廓"><figcaption>外轮廓</figcaption></figure></div></article>')
    montage.save(OUT/'montage.png')
    (OUT/'paths.json').write_text(json.dumps(rows, ensure_ascii=False,indent=2), encoding='utf-8')
    head = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>极光亮带外轮廓</title><style>
body{margin:32px auto;padding:0 18px;max-width:850px;font:16px/1.6 system-ui,sans-serif;color:#172636}
article{border-top:1px solid #ccd5db;padding:14px 0} article div{display:flex;gap:16px}
figure,p,h2{margin:0} h2{font-size:18px}
img{width:min(40vw,200px);height:170px;object-fit:contain;background:#191919}
</style><h1>极光亮带外轮廓</h1>
<p>同一裁剪内，每个分离出的亮区沿最外边缘描一圈。颜色用于区分相邻亮区。亮区在裁剪边缘被截断时，轮廓沿图框闭合。<a href="paths.json">轮廓坐标</a>按裁剪图像素记录，原点在左上角。</p>'''
    (OUT/'report.html').write_text(head + ''.join(cards) + '</html>',encoding='utf-8')
    print([(r['id'],len(r['contours'])) for r in rows])


if __name__ == '__main__':
    main()
