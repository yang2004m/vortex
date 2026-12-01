import os
import shutil

# 根目录（本脚本所在目录）
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# 原始图像所在目录
IMG_DIR = os.path.join(ROOT_DIR, "image")

# 划分后的输出目录
TRAIN_DIR = os.path.join(ROOT_DIR, "train")
VAL_DIR = os.path.join(ROOT_DIR, "val")

# txt 文件路径
TRAIN_TXT = os.path.join(ROOT_DIR, "train.txt")
VAL_TXT = os.path.join(ROOT_DIR, "val.txt")


def parse_split_file(txt_path):
    """
    解析 train.txt / val.txt
    默认格式： 文件名 标签
              N2003xxxx.png 0
    返回：[(img_name, label), ...]
    """
    pairs = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                print(f"[WARN] 行格式不对（跳过）：{line}")
                continue
            img_name, label = parts[0], parts[1]
            pairs.append((img_name, label))
    return pairs


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def split_dataset():
    # 创建 train/val 下的 0/1 子文件夹
    for base_dir in [TRAIN_DIR, VAL_DIR]:
        for lab in ["0", "1"]:
            ensure_dir(os.path.join(base_dir, lab))

    # 处理 train
    train_pairs = parse_split_file(TRAIN_TXT)
    print(f"[INFO] train 样本数: {len(train_pairs)}")
    for img_name, label in train_pairs:
        src_path = os.path.join(IMG_DIR, img_name)
        dst_dir = os.path.join(TRAIN_DIR, str(label))
        ensure_dir(dst_dir)
        dst_path = os.path.join(dst_dir, img_name)

        if not os.path.exists(src_path):
            print(f"[WARN] 找不到图片( train ): {src_path}")
            continue

        shutil.copy(src_path, dst_path)  # 想移动就改成 shutil.move
        # print(f"copy {src_path} -> {dst_path}")

    # 处理 val
    val_pairs = parse_split_file(VAL_TXT)
    print(f"[INFO] val 样本数: {len(val_pairs)}")
    for img_name, label in val_pairs:
        src_path = os.path.join(IMG_DIR, img_name)
        dst_dir = os.path.join(VAL_DIR, str(label))
        ensure_dir(dst_dir)
        dst_path = os.path.join(dst_dir, img_name)

        if not os.path.exists(src_path):
            print(f"[WARN] 找不到图片( val ): {src_path}")
            continue

        shutil.copy(src_path, dst_path)  # 想移动就改成 shutil.move
        # print(f"copy {src_path} -> {dst_path}")

    print("[DONE] 数据划分完成！")
    print("train 目录：", TRAIN_DIR)
    print("val   目录：", VAL_DIR)


if __name__ == "__main__":
    split_dataset()
