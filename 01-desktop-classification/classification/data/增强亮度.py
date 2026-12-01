import os
import cv2
import numpy as np

# ========= 你只改这里 =========
IMG_PATH = r"D:\Study\classification\data\N20060303G040750.jpg"
OUT_PATH = r"D:\Study\classification\data\增强后"

# 只增强最亮这部分（越大越“更少区域被增强”）
AURORA_Q = 85          # 80~92 推荐；85 表示只增强亮度排前 15% 的区域

# 提亮强度（越接近 1 越“几乎不变”）
GAMMA = 0.75           # 0.88~0.97 推荐；0.92 很温和

# 最终与原图混合比例（越小越接近原图）
MIX_ALPHA = 0.35       # 0.2~0.5 推荐；0.35 很自然

# mask 平滑程度（越大过渡越柔和）
MASK_BLUR = 31         # 建议 21/31/41（必须奇数）

# 圆外保持不变/黑色（适合你这种圆形视场）
KEEP_CIRCLE_ONLY = True
CIRCLE_MARGIN = 0.02
# ============================


def imread_unicode_gray(path):
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    return img

def imwrite_unicode(path, img):
    ext = os.path.splitext(path)[1].lower()
    if ext == "":
        ext = ".png"
        path += ext
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise RuntimeError("imencode failed")
    buf.tofile(path)

def circle_mask(h, w, margin=0.0):
    cy, cx = h / 2.0, w / 2.0
    r = min(h, w) * 0.5 * (1.0 - float(margin))
    yy, xx = np.ogrid[:h, :w]
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r * r)

def gamma_lut(gamma):
    lut = np.array([((i / 255.0) ** gamma) * 255 for i in range(256)], dtype=np.uint8)
    return lut

def main():
    img = imread_unicode_gray(IMG_PATH)
    if img is None:
        raise FileNotFoundError(IMG_PATH)

    h, w = img.shape
    valid = np.ones((h, w), dtype=bool)
    if KEEP_CIRCLE_ONLY:
        valid = circle_mask(h, w, margin=CIRCLE_MARGIN)

    # 1) 基于分位数找“极光亮区”（只在圆内统计）
    vals = img[valid]
    thr = np.percentile(vals, AURORA_Q)
    mask = np.zeros_like(img, dtype=np.float32)
    mask[(img >= thr) & valid] = 1.0

    # 2) soft mask：模糊 + 归一化（过渡自然，不会很突兀）
    k = int(MASK_BLUR)
    if k % 2 == 0:
        k += 1
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    mmax = mask[valid].max() if valid.any() else mask.max()
    if mmax > 1e-6:
        mask = mask / mmax
    mask = np.clip(mask, 0.0, 1.0)

    # 3) 对亮区做很温和的 gamma 提亮
    lut = gamma_lut(float(GAMMA))
    bright = cv2.LUT(img, lut)

    # 4) 只在 mask 区域融合，并且整体再与原图轻混合，保证“变化不大”
    local = (img.astype(np.float32) * (1.0 - mask) + bright.astype(np.float32) * mask)
    out = (img.astype(np.float32) * (1.0 - float(MIX_ALPHA)) + local * float(MIX_ALPHA))
    out = np.clip(out, 0, 255).astype(np.uint8)

    # 圆外保持原样（或保持黑）
    if KEEP_CIRCLE_ONLY:
        out[~valid] = img[~valid]

    imwrite_unicode(OUT_PATH, out)
    print("saved ->", OUT_PATH)

if __name__ == "__main__":
    main()
