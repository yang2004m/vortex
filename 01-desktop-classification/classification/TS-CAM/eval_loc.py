# tscam_locate_folder_eval.py
import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from torchvision import transforms
from models_vit_tscam_和vis相关 import TSCAM

# ========= 配置 =========
CKPT_PATH   = r"D:\Study\classification\TS-CAM\ckpt_cls\AuroraBinary\deit_tscam_base_patch16_224_tscam\ckpt\model_best.pth"
INPUT_DIR   = r"D:\Study\classification\data\Aurora\loc_test"          # 输入图片根目录
OUTPUT_DIR  = r"D:\Study\classification\newresult\tscam"      # 输出可视化根目录

# ★★ 总的 box.txt 路径（就是你截图里的那个文件）★★
BOX_TXT_PATH = r"D:\Study\classification\data\Aurora\box.txt"

IMG_SIZE    = 224
NUM_CLASSES = 2

# 只保留 CAM 中最亮的 top_ratio 部分来取框，值越小框越小
TOP_RATIO   = 0.03     # 例如 0.10 = 最亮 10% 像素，觉得框大就再减小

# IoU 阈值，大于等于这个值算“定位正确（TP）”
IOU_THR     = 0.1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ======== 工具函数 ========
def get_transform():
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def iter_images(root):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name.lower().endswith(exts):
                full_path = os.path.join(dirpath, name)
                rel_path  = os.path.relpath(full_path, root)
                yield full_path, rel_path


def ensure_dir_for_file(path):
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)


def overlay_and_save(pil_img, mask_pred, bbox, save_path):
    """原图 + 框 + 热力图 叠加在一张图上保存"""
    im_np = np.array(pil_img)  # H, W, 3

    # 画框
    im_box = im_np.copy()
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        im_box = cv2.rectangle(
            im_box, (int(x1), int(y1)), (int(x2), int(y2)),
            color=(255, 0, 0), thickness=2
        )

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(im_box, aspect='equal')
    ax.imshow(
        mask_pred, aspect='equal', cmap=plt.cm.jet,
        alpha=0.35, interpolation='bilinear'
    )
    ax.axis('off')
    plt.tight_layout()
    ensure_dir_for_file(save_path)
    fig.savefig(save_path, dpi=200, bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def get_bbox_from_heatmap(mask_pred, top_ratio=0.15):
    """
    根据热力图取框：只保留最亮 top_ratio 比例的像素，再取最大连通域。
    mask_pred: 归一化到 [0,1] 的 2D numpy 数组 (H, W)
    top_ratio: 保留的最亮像素比例，越小框越小
    返回: [x1, y1, x2, y2] 或 None
    """
    h, w = mask_pred.shape

    vals = mask_pred[mask_pred > 0]
    if vals.size == 0:
        return None

    thr = np.quantile(vals, 1.0 - top_ratio)   # 比如 0.93 分位 = 最亮 7%

    binary = (mask_pred >= thr).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    x, y, w_box, h_box = cv2.boundingRect(c)
    return [x, y, x + w_box, y + h_box]


# ======== 读取 box.txt 里的所有 GT 框 ========
def load_all_gt_boxes(box_txt_path):
    """
    box.txt 每行格式类似：
    N20031228G060010.jpg  265.73 169.99 331.39 228.69 ...
    只用前 4 个数作为 [x1, y1, x2, y2]
    """
    gt_dict = {}
    if not os.path.isfile(box_txt_path):
        print(f"[WARN] GT file not found: {box_txt_path}")
        return gt_dict

    with open(box_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 5:
                continue
            fname = parts[0]              # 例如 N20031228G060010.jpg
            x1, y1, x2, y2 = map(float, parts[1:5])
            gt_dict[fname] = [x1, y1, x2, y2]

    print(f"[INFO] Loaded {len(gt_dict)} GT boxes from {box_txt_path}")
    return gt_dict


def box_iou(boxA, boxB):
    """计算两个框的 IoU, box: [x1, y1, x2, y2]"""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0.0, xB - xA)
    interH = max(0.0, yB - yA)
    interArea = interW * interH

    if interArea <= 0:
        return 0.0

    boxAArea = max(0.0, boxA[2] - boxA[0]) * max(0.0, boxA[3] - boxA[1])
    boxBArea = max(0.0, boxB[2] - boxB[0]) * max(0.0, boxB[3] - boxB[1])
    return interArea / (boxAArea + boxBArea - interArea + 1e-6)


# ======== 加载 TS-CAM 模型并导入 ViT 权重 ========
def load_tscam_from_vit_ckpt(ckpt_path):
    model = TSCAM(
        img_size=IMG_SIZE,
        patch_size=16,
        num_classes=NUM_CLASSES,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu")
    vit_state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

    vit_state = {k: v for k, v in vit_state.items()
                 if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(vit_state, strict=False)
    print("Loaded ViT weights.")
    print("  Missing keys:", missing)
    print("  Unexpected keys:", unexpected)

    model.to(DEVICE)
    model.eval()
    return model


# ======== 主流程 ========
def run_folder():
    transform = get_transform()
    model = load_tscam_from_vit_ckpt(CKPT_PATH)

    # 1) 先一次性读入所有 GT 框
    gt_boxes_dict = load_all_gt_boxes(BOX_TXT_PATH)

    TP = FP = FN = 0
    num_imgs = 0

    for img_path, rel in iter_images(INPUT_DIR):
        num_imgs += 1
        save_name = os.path.splitext(rel)[0] + "_tscam.png"
        save_path = os.path.join(OUTPUT_DIR, save_name)

        pil_img = Image.open(img_path).convert("RGB")
        x = transform(pil_img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits, cams = model(x, return_cam=True)

        probs = F.softmax(logits, dim=-1)
        pred_cls = int(probs.argmax(dim=-1).item())

        cam = cams[0, pred_cls].detach().cpu().numpy()
        cam_resized = cv2.resize(cam, pil_img.size)

        cmin, cmax = cam_resized.min(), cam_resized.max()
        if cmax > cmin:
            mask_pred = (cam_resized - cmin) / (cmax - cmin)
        else:
            mask_pred = cam_resized - cmin

        # 预测框（只取最亮 top_ratio 的区域）
        pred_box = get_bbox_from_heatmap(mask_pred, top_ratio=TOP_RATIO)

        # 用“文件名”在 dict 里查 GT 框
        fname = os.path.basename(img_path)  # N20031228G060010.jpg
        gt_box = gt_boxes_dict.get(fname, None)

        # 计算 TP / FP / FN
        if pred_box is not None and gt_box is not None:
            iou = box_iou(pred_box, gt_box)
            if iou >= IOU_THR:
                TP += 1
            else:
                FP += 1
        elif pred_box is not None and gt_box is None:
            FP += 1
        elif pred_box is None and gt_box is not None:
            FN += 1
        # 两者都 None 就跳过

        overlay_and_save(pil_img, mask_pred, pred_box, save_path)
        print(f"[{num_imgs}] {fname}  ->  saved TS-CAM vis  (TP={TP}, FP={FP}, FN={FN})")

    # 2) 计算 P_loc 和 R_loc
    Ploc = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    Rloc = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    print("\n====== Localization Evaluation ======")
    print(f"Total images: {num_imgs}")
    print(f"TP: {TP}, FP: {FP}, FN: {FN}")
    print(f"P_loc = TP / (TP + FP) = {Ploc:.4f}")
    print(f"R_loc = TP / (TP + FN) = {Rloc:.4f}")


if __name__ == "__main__":
    run_folder()
