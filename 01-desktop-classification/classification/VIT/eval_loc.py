# tscam_locate_folder_eval.py  (for AuroraCATR 440x440, 1-ch)
import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from torchvision import transforms
from functools import partial
import torch.nn as nn

# ✅ 导入你的模型工厂函数（推荐）
from VIT.models.CATR import aurora_catr_440_p22


# ========= 配置 =========
CKPT_PATH   = r"D:\Study\classification\CATR\result\model_best.pth"
INPUT_DIR   = r"D:\Study\classification\data\Aurora\loc_test"
OUTPUT_DIR  = r"D:\Study\classification\cam_output\aurora_catr_440"

BOX_TXT_PATH = r"D:\Study\classification\data\Aurora\box.txt"

IMG_SIZE    = 440          # ✅ 440
NUM_CLASSES = 2

TOP_RATIO   = 0.03         # CAM最亮像素比例（越小框越小）
IOU_THR     = 0.1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ======== 工具函数 ========
def get_transform():
    # ✅ 灰度 1 通道 + 440 + normalize([0.5],[0.5])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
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


def overlay_and_save(pil_img_rgb, mask_pred, bbox, save_path):
    """RGB 原图 + bbox + heatmap 叠加保存"""
    im_np = np.array(pil_img_rgb)

    im_box = im_np.copy()
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        im_box = cv2.rectangle(
            im_box, (int(x1), int(y1)), (int(x2), int(y2)),
            color=(255, 0, 255), thickness=2
        )

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(im_box, aspect='equal')
    ax.imshow(mask_pred, aspect='equal', cmap=plt.cm.jet, alpha=0.35, interpolation='bilinear')
    ax.axis('off')
    plt.tight_layout()
    ensure_dir_for_file(save_path)
    fig.savefig(save_path, dpi=200, bbox_inches='tight', pad_inches=0)
    plt.close(fig)


def get_bbox_from_heatmap(mask_pred, top_ratio=0.15):
    """
    根据热力图取框：只保留最亮 top_ratio 的像素 -> 最大连通域外接框
    mask_pred: [0,1] 的 (H,W)
    """
    h, w = mask_pred.shape
    vals = mask_pred[mask_pred > 0]
    if vals.size == 0:
        return None

    thr = np.quantile(vals, 1.0 - top_ratio)
    binary = (mask_pred >= thr).astype(np.uint8)

    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    x, y, w_box, h_box = cv2.boundingRect(c)
    return [x, y, x + w_box, y + h_box]


def load_all_gt_boxes(box_txt_path):
    """box.txt: fname x1 y1 x2 y2 ..."""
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
            fname = parts[0]
            x1, y1, x2, y2 = map(float, parts[1:5])
            gt_dict[fname] = [x1, y1, x2, y2]

    print(f"[INFO] Loaded {len(gt_dict)} GT boxes from {box_txt_path}")
    return gt_dict


def box_iou(boxA, boxB):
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


# ======== 关键：正确加载 CATR checkpoint ========
def load_catr_from_ckpt(ckpt_path):
    # ✅ 直接用工厂函数，保证结构参数一致（440/22/1ch/512/8/8）
    model = aurora_catr_440_p22(pretrained=False)

    ckpt = torch.load(ckpt_path, map_location="cpu")

    # ✅ 你的训练脚本保存的是 {"model": state_dict, ...}
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    # 兼容 DataParallel: 去掉 "module."
    new_state = {}
    for k, v in state.items():
        nk = k.replace("module.", "") if k.startswith("module.") else k
        new_state[nk] = v
    state = new_state

    msg = model.load_state_dict(state, strict=True)
    print("[INFO] Loaded ckpt:", ckpt_path)
    print("[INFO] load_state_dict:", msg)

    model.to(DEVICE)
    model.eval()
    return model


# ======== 主流程 ========
def run_folder():
    transform = get_transform()
    model = load_catr_from_ckpt(CKPT_PATH)

    gt_boxes_dict = load_all_gt_boxes(BOX_TXT_PATH)

    TP = FP = FN = 0
    num_imgs = 0

    for img_path, rel in iter_images(INPUT_DIR):
        num_imgs += 1
        save_name = os.path.splitext(rel)[0] + "_cam.png"
        save_path = os.path.join(OUTPUT_DIR, save_name)

        # ✅ 原图用于可视化：转 RGB
        pil_vis = Image.open(img_path).convert("RGB")
        # ✅ 输入模型：灰度（transform 里会做 grayscale）
        x = transform(pil_vis).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out = model(x, return_cam=True)  # eval 下通常返回 (logits, cams, pre_map)

        if isinstance(out, (tuple, list)) and len(out) >= 2:
            logits = out[0]
            cams = out[1]
        else:
            # 极端兜底：只有 logits
            logits = out
            cams = None

        probs = F.softmax(logits, dim=-1)
        pred_cls = int(probs.argmax(dim=-1).item())

        if cams is None:
            print(f"[{num_imgs}] {os.path.basename(img_path)}  ->  cams is None, skip.")
            continue

        # cams: (B, 2, gh, gw) 取预测类别那张
        cam = cams[0, pred_cls].detach().cpu().numpy()
        cam_resized = cv2.resize(cam, pil_vis.size)  # resize 到原图尺寸

        cmin, cmax = cam_resized.min(), cam_resized.max()
        if cmax > cmin:
            mask_pred = (cam_resized - cmin) / (cmax - cmin)
        else:
            mask_pred = cam_resized - cmin

        pred_box = get_bbox_from_heatmap(mask_pred, top_ratio=TOP_RATIO)

        fname = os.path.basename(img_path)
        gt_box = gt_boxes_dict.get(fname, None)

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

        overlay_and_save(pil_vis, mask_pred, pred_box, save_path)
        print(f"[{num_imgs}] {fname} -> saved (TP={TP}, FP={FP}, FN={FN})")

    Ploc = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    Rloc = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    print("\n====== Localization Evaluation ======")
    print(f"Total images: {num_imgs}")
    print(f"TP: {TP}, FP: {FP}, FN: {FN}")
    print(f"P_loc = {Ploc:.4f}")
    print(f"R_loc = {Rloc:.4f}")


if __name__ == "__main__":
    run_folder()
