# brightness_masked_run.py
# PyCharm 直接运行：只改 FOLDER

from pathlib import Path
import cv2
import numpy as np
from collections import Counter

# ===================== 你只改这里 =====================
FOLDER = r"D:\Study\classification\data\Aurora\loc_test"
RECURSIVE = True
TOPK = 10
# 用于找“有效区域(圆盘)”的阈值：大多数数据这几个都能用
MASK_GRAY_THR = 5          # 灰度 > 5 认为是有效区域（排除纯黑背景）
# 分桶阈值用分位数（自适应，不写死）
DARK_Q = 0.25              # p50 在全数据的 25% 分位以下 -> DARK
NOISE_Q = 0.90             # outlier_risk 在全数据的 90% 分位以上 -> BRIGHT_NOISE_RISK
# =====================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def imread_unicode(path: str):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def list_images(folder: str, recursive: bool = True):
    root = Path(folder)
    it = root.rglob("*") if recursive else root.glob("*")
    paths = []
    for p in it:
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            paths.append(str(p))
    return sorted(paths)


def get_valid_mask(gray: np.ndarray) -> np.ndarray:
    """
    生成有效区域mask（圆盘内部），排除黑背景。
    """
    mask = (gray > MASK_GRAY_THR).astype(np.uint8) * 255

    # 形态学闭运算填洞 + 去噪
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)

    # 取最大连通区域（通常就是圆盘）
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return mask.astype(bool)

    largest = max(cnts, key=cv2.contourArea)
    mask2 = np.zeros_like(mask)
    cv2.drawContours(mask2, [largest], -1, 255, thickness=-1)
    return mask2.astype(bool)


def compute_metrics_masked(img_bgr: np.ndarray):
    """
    在有效区域（圆盘内部）计算：
      exposure_p50: 亮度中位数（整体曝光/暗不暗）
      outlier_risk: 极亮噪声风险（越大越可能被小亮斑吸走）
        用更稳的： outlier_risk = p99 / (p95 + eps)
        - 有极亮点：p99 会显著大于 p95 => 比值大
        - 亮但均匀：p99≈p95 => 比值接近 1
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    m = get_valid_mask(gray)

    vals = gray[m]
    if vals.size < 100:  # 极端情况防崩
        vals = gray.reshape(-1)

    p50 = float(np.percentile(vals, 50))
    p95 = float(np.percentile(vals, 95))
    p99 = float(np.percentile(vals, 99))
    std = float(vals.std())

    eps = 1e-6
    outlier_risk = p99 / (p95 + eps)

    return p50, outlier_risk, std


def main():
    paths = list_images(FOLDER, recursive=RECURSIVE)
    if not paths:
        print("没找到图片，请检查 FOLDER。")
        return

    rec = []
    bad = 0
    for p in paths:
        img = imread_unicode(p)
        if img is None:
            bad += 1
            continue
        p50, outl, std = compute_metrics_masked(img)
        rec.append((p, p50, outl, std))

    if not rec:
        print("全部读取失败。")
        return

    p50_all = np.array([x[1] for x in rec], dtype=np.float32)
    out_all = np.array([x[2] for x in rec], dtype=np.float32)

    dark_thr = float(np.quantile(p50_all, DARK_Q))
    noise_thr = float(np.quantile(out_all, NOISE_Q))

    def tag(p50, outl):
        if p50 <= dark_thr:
            return "DARK"
        if outl >= noise_thr:
            return "BRIGHT_NOISE_RISK"
        return "NORMAL"

    rec2 = [(p, p50, outl, std, tag(p50, outl)) for (p, p50, outl, std) in rec]
    cnt = Counter([x[4] for x in rec2])

    print("=" * 80)
    print(f"Folder: {FOLDER}")
    print(f"Images: {len(rec2)} (failed: {bad})")
    print(f"Thresholds (adaptive): DARK if p50 <= {dark_thr:.2f}  |  NOISE if outlier >= {noise_thr:.3f}")
    print(f"Counts: {dict(cnt)}")
    print("=" * 80)

    # 最暗
    rec_dark = sorted(rec2, key=lambda x: x[1])
    print(f"\n[Top {TOPK} darkest (masked p50)]")
    for p, p50, outl, std, t in rec_dark[:TOPK]:
        print(f"p50={p50:7.2f}  outlier={outl:6.3f}  std={std:7.2f}  {t}\t{p}")

    # 最亮噪声风险
    rec_noise = sorted(rec2, key=lambda x: x[2], reverse=True)
    print(f"\n[Top {TOPK} highest outlier risk (masked)]")
    for p, p50, outl, std, t in rec_noise[:TOPK]:
        print(f"p50={p50:7.2f}  outlier={outl:6.3f}  std={std:7.2f}  {t}\t{p}")


if __name__ == "__main__":
    main()
