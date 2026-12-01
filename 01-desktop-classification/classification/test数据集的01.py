# check_val_labels.py
import os
import numpy as np
from torchvision.datasets import ImageFolder
from torchvision import transforms

def main():
    data_root = r"D:\Study\classification\data\Aurora-tscam调整后"  # <<< 改成你的数据根目录
    val_dir = os.path.join(data_root, "val")
    assert os.path.isdir(val_dir), f"missing: {val_dir}"

    # 不做任何训练增强，随便一个 transform 让 ImageFolder 能初始化
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])

    val_ds = ImageFolder(val_dir, transform=tf)

    print("[INFO] val_dir:", val_dir)
    print("[INFO] classes (folder->label):", val_ds.classes)  # 例如 ['0','1']
    print("[INFO] class_to_idx:", val_ds.class_to_idx)        # 例如 {'0':0,'1':1}
    print("[INFO] total samples:", len(val_ds.samples))

    # 打印前10条：index / label / path
    print("\n==== first 10 samples (idx, label, path) ====")
    for i in range(min(10, len(val_ds.samples))):
        p, y = val_ds.samples[i]
        print(i, y, p)

    # 自动检查：路径里的文件夹名 是否 和 label 一致
    wrong = 0
    for p, y in val_ds.samples:
        folder = os.path.basename(os.path.dirname(p))  # '0' or '1'
        # 期望标签：根据 class_to_idx
        exp = val_ds.class_to_idx.get(folder, None)
        if exp is None or exp != y:
            wrong += 1

    print("\n[CHECK] mismatched (folder name vs label) =", wrong)

    # 统计真实分布（按 samples 里的 label）
    ys = [y for _, y in val_ds.samples]
    cnt = np.bincount(ys, minlength=len(val_ds.classes))
    print("[INFO] val label counts:", cnt)

if __name__ == "__main__":
    main()
