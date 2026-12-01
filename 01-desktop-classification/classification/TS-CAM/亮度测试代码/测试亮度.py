# brightness_folder_run.py
# PyCharm 里直接运行：修改 FOLDER 和 MODE，然后点 Run

from pathlib import Path
import cv2
import numpy as np

# ===================== 你只改这里 =====================
FOLDER = r"D:\Study\classification\data\Aurora\loc_test"   # 图片文件夹路径（改成你的）
RECURSIVE = True            # True: 遍历子文件夹；False: 只扫当前文件夹
MODE = "p99"                # "mean" | "std" | "p95" | "p99" | "bright_ratio" | "mean_v" | "p95_v"
TOPK = 10                   # 打印最暗/最亮各 TOPK 张
SAVE_CSV = False            # 是否保存CSV
CSV_PATH = r"D:\out\brightness.csv"  # 保存CSV路径（SAVE_CSV=True时有效）
# =====================================================

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def imread_unicode(path: str):
    """支持中文路径读取"""
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return img


def compute_bi(img_bgr: np.ndarray, mode: str = "p95") -> float:
    """
    亮度指标 b_i：
      mean: 灰度均值（整体亮度）
      std:  灰度标准差（整体对比度）
      p95:  灰度95分位（更贴“亮斑”）
      p99:  灰度99分位（更贴“亮斑极值”）
      bright_ratio: 超过本图90分位的像素占比（亮斑面积）
      mean_v/p95_v: HSV 的 V 通道统计
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    flat = gray.reshape(-1)

    if mode == "mean":
        return float(flat.mean())
    if mode == "std":
        return float(flat.std())
    if mode == "p95":
        return float(np.percentile(flat, 95))
    if mode == "p99":
        return float(np.percentile(flat, 99))
    if mode == "bright_ratio":
        thr = np.percentile(flat, 90)
        return float((flat > thr).mean())

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.float32).reshape(-1)
    if mode == "mean_v":
        return float(v.mean())
    if mode == "p95_v":
        return float(np.percentile(v, 95))

    raise ValueError(f"Unknown MODE: {mode}")


def list_images(folder: str, recursive: bool = True):
    root = Path(folder)
    if not root.exists():
        raise FileNotFoundError(f"Folder not found: {folder}")

    it = root.rglob("*") if recursive else root.glob("*")
    paths = []
    for p in it:
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            paths.append(str(p))
    return sorted(paths)


def main():
    img_paths = list_images(FOLDER, recursive=RECURSIVE)
    if not img_paths:
        print("没找到图片，请检查 FOLDER 路径/图片后缀。")
        return

    records = []
    bad = 0

    for p in img_paths:
        img = imread_unicode(p)
        if img is None:
            bad += 1
            continue
        bi = compute_bi(img, mode=MODE)
        records.append((p, bi))

    if not records:
        print("图片读取全部失败（可能格式不支持）。")
        return

    b = np.array([x[1] for x in records], dtype=np.float32)
    b_min, b_med, b_max = float(b.min()), float(np.median(b)), float(b.max())
    b_mean, b_std = float(b.mean()), float(b.std())

    low_n = int((b <= b_med).sum())
    high_n = int((b > b_med).sum())

    print("=" * 60)
    print(f"Folder: {FOLDER}")
    print(f"Recursive: {RECURSIVE}")
    print(f"Mode: {MODE}")
    print(f"Images: {len(records)} (failed: {bad})")
    print(f"b_i stats: min={b_min:.4f}, median={b_med:.4f}, max={b_max:.4f}, mean={b_mean:.4f}, std={b_std:.4f}")
    print(f"Median split groups: low={low_n}, high={high_n}")
    print("=" * 60)

    records_sorted = sorted(records, key=lambda x: x[1])
    k = max(1, int(TOPK))

    print(f"\n[Top {k} darkest]")
    for p, bi in records_sorted[:k]:
        print(f"{bi:.4f}\t{p}")

    print(f"\n[Top {k} brightest]")
    for p, bi in records_sorted[-k:][::-1]:
        print(f"{bi:.4f}\t{p}")

    if SAVE_CSV:
        out = Path(CSV_PATH)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            f.write("path,b_i\n")
            for p, bi in records:
                p2 = p.replace('"', '""')
                f.write(f"\"{p2}\",{bi}\n")
        print(f"\nSaved CSV: {out}")


if __name__ == "__main__":
    main()
