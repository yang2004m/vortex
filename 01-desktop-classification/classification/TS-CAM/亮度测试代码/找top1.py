# judge_g_tiny_bright_run_v2.py
# 目标：只防“小而亮点”，尽量不把“亮弧带/亮涡旋”算成 g=1
# PyCharm 直接运行：只改 FOLDER 和参数

from pathlib import Path
import cv2
import numpy as np

# ===================== 你只改这里 =====================
FOLDER = r"D:\Study\classification\data\Aurora\loc_test"
RECURSIVE = True

MASK_GRAY_THR = 5
USE_LARGEST_COMPONENT_VALID = True

# 1) 提取“小亮点”的尺度：核越大，越能把大弧带当背景去掉（建议 17~31 之间试）
OPEN_KERNEL = 21  # 必须奇数，17/21/25/31 试一下

# 2) 在 tophat 上取极值阈值：越接近1，越严格（建议 0.995=top0.5%）
TOPHAT_Q = 0.995

# 3) “小”的约束：最大亮点面积占比（越小越严格）
MAX_AREA_RATIO = 0.0015   # 0.15%（可试 0.001~0.003）

# 4) 用 score 控制 g=1 数量：取 score 排名前 (1-TOP_RISK_Q) 的样本为 g=1
TOP_RISK_Q = 0.90         # 0.90=top10% 做 g=1；0.85=top15%

# 可选：tophat 峰值太小的直接忽略（防暗图噪声）
MIN_PEAK = 8.0            # 0~255尺度上，建议 6~15

PRINT_ALL_LIST = True
# =====================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def imread_unicode(path: str):
    data = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def list_images(folder: str, recursive: bool = True):
    root = Path(folder)
    it = root.rglob("*") if recursive else root.glob("*")
    out = []
    for p in it:
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            out.append(str(p))
    return sorted(out)


def largest_cc(mask_u8: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros_like(mask_u8, dtype=bool)
    c = max(cnts, key=cv2.contourArea)
    out = np.zeros_like(mask_u8)
    cv2.drawContours(out, [c], -1, 255, thickness=-1)
    return out.astype(bool)


def get_valid_mask(gray: np.ndarray) -> np.ndarray:
    m = (gray > MASK_GRAY_THR).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    if USE_LARGEST_COMPONENT_VALID:
        return largest_cc(m)
    return m.astype(bool)


def tiny_bright_score(gray: np.ndarray, valid: np.ndarray):
    """
    返回：
      score: 越大越“又亮又小”的亮点（更像干扰小亮点）
      best_area_ratio: 最符合条件的亮点面积占比
      best_peak: tophat 峰值（局部突刺亮度）
      num_cc: 候选连通域数量
    """
    Avalid = float(valid.sum())
    if Avalid < 50:
        return 0.0, 1.0, 0.0, 0

    # 用形态学开运算估计大尺度背景，再做顶帽：突出小亮点
    g_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_KERNEL, OPEN_KERNEL))
    bg = cv2.morphologyEx(g_u8, cv2.MORPH_OPEN, k)  # 大尺度结构
    tophat = g_u8.astype(np.float32) - bg.astype(np.float32)
    tophat[~valid] = 0.0

    vals = tophat[valid]
    if vals.size < 50:
        return 0.0, 1.0, 0.0, 0

    thr = float(np.quantile(vals, TOPHAT_Q))
    cand = (tophat >= thr) & valid
    if cand.sum() == 0:
        return 0.0, 1.0, 0.0, 0

    cand_u8 = (cand.astype(np.uint8) * 255)
    cnts, _ = cv2.findContours(cand_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0, 1.0, 0.0, 0

    best_score = 0.0
    best_area_ratio = 1.0
    best_peak = 0.0

    for c in cnts:
        area = float(cv2.contourArea(c))
        if area <= 0:
            continue
        area_ratio = area / (Avalid + 1e-6)

        # 只关心“小”的亮点
        if area_ratio > MAX_AREA_RATIO:
            continue

        # 该连通域内的 peak（局部突刺强度）
        mask = np.zeros_like(cand_u8)
        cv2.drawContours(mask, [c], -1, 255, thickness=-1)
        peak = float(tophat[mask > 0].max()) if (mask > 0).any() else 0.0

        if peak < MIN_PEAK:
            continue

        # “又亮又小”的分数：亮度越高、面积越小越大
        score = peak / (area_ratio + 1e-6)

        if score > best_score:
            best_score = score
            best_area_ratio = area_ratio
            best_peak = peak

    num_cc = len(cnts)
    return best_score, best_area_ratio, best_peak, num_cc


def main():
    paths = list_images(FOLDER, recursive=RECURSIVE)
    if not paths:
        print("没找到图片，请检查 FOLDER。")
        return

    records = []
    for p in paths:
        img = imread_unicode(p)
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        valid = get_valid_mask(gray)

        score, area_ratio, peak, num_cc = tiny_bright_score(gray, valid)
        records.append((p, score, area_ratio, peak, num_cc))

    if not records:
        print("没有有效图片。")
        return

    scores = np.array([r[1] for r in records], dtype=np.float32)
    # 只在 score>0 的样本上算阈值，避免全0拉低阈值
    pos_scores = scores[scores > 0]
    if pos_scores.size == 0:
        print("所有样本 score 都为0（说明没有明显“小而亮点”或参数太严）。")
        return

    thr = float(np.quantile(pos_scores, TOP_RISK_Q))

    out = []
    for p, score, area_ratio, peak, num_cc in records:
        g = 1 if score >= thr and score > 0 else 0
        out.append((p, g, score, area_ratio, peak, num_cc))

    g1_list = [x for x in out if x[1] == 1]
    g0_list = [x for x in out if x[1] == 0]

    print("=" * 110)
    print(f"Folder: {FOLDER}")
    print(f"Images: {len(out)}")
    print(f"OPEN_KERNEL={OPEN_KERNEL}, TOPHAT_Q={TOPHAT_Q}, MAX_AREA_RATIO={MAX_AREA_RATIO}, MIN_PEAK={MIN_PEAK}")
    print(f"TOP_RISK_Q={TOP_RISK_Q} => threshold(score)={thr:.3f}")
    print(f"Counts: g=1 -> {len(g1_list)}, g=0 -> {len(g0_list)}")
    print("=" * 110)

    # 打印最危险的（score最高）
    out_sorted = sorted(out, key=lambda x: x[2], reverse=True)
    print("\n[Top 20 highest score (最像“小而亮点干扰”的)]")
    for p, g, score, ar, peak, num_cc in out_sorted[:20]:
        print(f"g={g} score={score:10.2f}  area_ratio={ar:.6f}  peak={peak:6.1f}  cc={num_cc:2d}  {p}")

    if PRINT_ALL_LIST:
        print("\n" + "=" * 45 + " ALL g=1 " + "=" * 45)
        for p, g, score, ar, peak, num_cc in g1_list:
            print(f"g=1 score={score:10.2f}  area_ratio={ar:.6f}  peak={peak:6.1f}  {p}")

        print("\n" + "=" * 45 + " ALL g=0 " + "=" * 45)
        for p, g, score, ar, peak, num_cc in g0_list:
            print(f"g=0 score={score:10.2f}  area_ratio={ar:.6f}  peak={peak:6.1f}  {p}")


if __name__ == "__main__":
    main()
