# eval_loc_resnet_gradcam.py
# ResNet18 + 标准 Grad-CAM 定位评估脚本
# - 读取 box.txt 做 Ploc / Rloc / mean IoU
# - 每张图保存 grad-cam 可视化（只画预测框，不画 GT 框）

import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


# ===================== 配置区域 =====================

# 1. 训练好的 ResNet checkpoint（改成你的）
CKPT_PATH = r"D:\Study\classification\result\aurora_resnet_cam\resnet_cam_resnet18_aurora_20251212_180713_best.pth"

# 2. 要做定位评估的图片所在目录
IMG_DIR = r"D:\Study\classification\data\Aurora\loc_test"

# 3. GT 标注文件（你的 box.txt，格式：name x1 y1 x2 y2 ...）
BOX_TXT = r"D:\Study\classification\data\Aurora\box.txt"

# 4. 输出可视化结果目录
OUTPUT_DIR = r"D:\Study\classification\cam_output\aurora_resnet(gradcam)"

# 5. 模型 & Grad-CAM 相关
NUM_CLASSES = 2
IMG_SIZE = 224

# 只取最亮 top_ratio 的 CAM 部分做 bbox，越小框越小
TOP_RATIO = 0.03

# IoU 阈值 >= 该值算 TP
IOU_THR = 0.1

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# ===================== 工具函数 =====================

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
    for name in sorted(os.listdir(root)):
        if name.lower().endswith(exts):
            yield os.path.join(root, name), name   # full_path, filename


def ensure_dir_for_file(path):
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)


def get_bbox_from_heatmap(mask_pred, top_ratio=0.15):
    """
    根据热力图取框：只保留最亮 top_ratio 比例的像素，再取最大连通域。
    mask_pred: 归一化到 [0,1] 的 2D numpy 数组 (H, W)
    返回: [x1, y1, x2, y2] 或 None
    """
    h, w = mask_pred.shape

    vals = mask_pred[mask_pred > 0]
    if vals.size == 0:
        return None

    # 只保留最亮 top_ratio 的像素
    thr = np.quantile(vals, 1.0 - top_ratio)
    binary = (mask_pred >= thr).astype(np.uint8)

    # 形态学闭运算，连接碎块
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)

    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    x, y, w_box, h_box = cv2.boundingRect(c)
    return [x, y, x + w_box, y + h_box]


def box_iou(boxA, boxB):
    """
    IoU 计算, box: [x1,y1,x2,y2]
    """
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH

    if interArea <= 0:
        return 0.0

    boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
    iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
    return float(iou)


def overlay_and_save(pil_img, mask_pred, pred_box, save_path):
    """
    原图 + 热力图 + 预测框(红)
    不画 GT 框
    """
    img = np.array(pil_img)  # H,W,3

    vis = img.copy()
    if pred_box is not None:
        x1, y1, x2, y2 = map(int, pred_box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)  # 红色框

    heat = (mask_pred * 255).astype(np.uint8)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)

    blend = (0.5 * vis + 0.5 * heat).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(blend)
    ax.axis("off")
    plt.tight_layout()
    ensure_dir_for_file(save_path)
    fig.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


# ===================== 读取 box.txt =====================

def load_gt_from_box_txt(txt_path):
    """
    读取 box.txt
    每行: filename x1 y1 x2 y2 ...
    返回 dict: name -> [x1,y1,x2,y2]
    """
    gt_dict = {}
    if not os.path.isfile(txt_path):
        print(f"[WARN] GT box file not found: {txt_path}")
        return gt_dict

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.replace(",", " ").split()
            if len(parts) < 5:
                continue
            name = parts[0]
            try:
                x1, y1, x2, y2 = map(float, parts[1:5])
            except Exception:
                continue
            gt_dict[name] = [x1, y1, x2, y2]

    print(f"[INFO] Loaded {len(gt_dict)} GT boxes from {txt_path}")
    return gt_dict


# ===================== ResNet + Grad-CAM 包装器 =====================

class ResNetGradCAMWrapper(nn.Module):
    """
    标准 Grad-CAM：
    - hook 最后一层 conv (layer4)
    - 用梯度 GAP 出权重，对 feature map 加权求和
    """

    def __init__(self, backbone, num_classes):
        super().__init__()
        self.model = backbone
        self.num_classes = num_classes

        self.target_layer = self.model.layer4

        self.fmap = None
        self.grads = None

        self._register_hooks()

    def _register_hooks(self):
        def fwd_hook(module, inp, out):
            self.fmap = out
            out.register_hook(self.bwd_hook)

        self.target_layer.register_forward_hook(fwd_hook)

    def bwd_hook(self, grad):
        self.grads = grad

    def forward_cam(self, x):
        """
        返回:
            cam_small: numpy [h,w]  (未resize到原图)
            logits:   tensor [1,C]
        """
        self.model.eval()
        self.model.zero_grad()
        self.fmap = None
        self.grads = None

        logits = self.model(x)  # [1,C]

        # 只对预测类别算 Grad-CAM
        cls = logits.argmax(dim=1).item()
        one_hot = torch.zeros_like(logits)
        one_hot[0, cls] = 1.0

        self.model.zero_grad()
        logits.backward(gradient=one_hot, retain_graph=True)

        fmap = self.fmap        # [1,Cf,h,w]
        grads = self.grads      # [1,Cf,h,w]

        # GAP on grads -> 权重
        weights = grads.mean(dim=(2, 3), keepdim=True)  # [1,Cf,1,1]
        cam = (weights * fmap).sum(dim=1)               # [1,h,w]
        cam = F.relu(cam)

        cam_small = cam.squeeze(0).detach().cpu().numpy()
        return cam_small, logits


def build_resnet_gradcam(ckpt_path):
    backbone = models.resnet18(num_classes=NUM_CLASSES)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state", ckpt.get("state_dict", ckpt))

    # 兼容 DataParallel 前缀 "module."
    new_state = {}
    for k, v in state.items():
        if k.startswith("module."):
            new_state[k[7:]] = v
        else:
            new_state[k] = v

    missing, unexpected = backbone.load_state_dict(new_state, strict=False)
    print(f"[INFO] Loaded ckpt: {ckpt_path}")
    print("  missing:", missing)
    print("  unexpected:", unexpected)

    model = ResNetGradCAMWrapper(backbone, NUM_CLASSES)
    model.to(DEVICE)
    return model


# ===================== 主流程 =====================

def run_folder():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    transform = get_transform()
    gt_dict = load_gt_from_box_txt(BOX_TXT)
    model = build_resnet_gradcam(CKPT_PATH)

    TP = FP = FN = 0
    iou_list = []
    num_imgs = 0

    for img_path, fname in iter_images(IMG_DIR):
        num_imgs += 1
        pil_img = Image.open(img_path).convert("RGB")
        w0, h0 = pil_img.size

        x = transform(pil_img).unsqueeze(0).to(DEVICE)

        cam_small, logits = model.forward_cam(x)  # [h,w]
        cam_resized = cv2.resize(cam_small, (w0, h0))

        cmin, cmax = cam_resized.min(), cam_resized.max()
        if cmax > cmin:
            mask_pred = (cam_resized - cmin) / (cmax - cmin)
        else:
            mask_pred = cam_resized - cmin

        pred_box = get_bbox_from_heatmap(mask_pred, top_ratio=TOP_RATIO)

        gt_box = gt_dict.get(fname, None)

        status = "None"
        iou_print = None

        if pred_box is not None and gt_box is not None:
            iou = box_iou(pred_box, gt_box)
            iou_print = iou
            if iou >= IOU_THR:
                TP += 1
                status = "TP"
                iou_list.append(iou)
            else:
                FP += 1
                status = "FP(iou<thr)"
        elif pred_box is not None and gt_box is None:
            FP += 1
            status = "FP(noGT)"
        elif pred_box is None and gt_box is not None:
            FN += 1
            status = "FN(miss)"
        else:
            status = "OK(no box)"

        out_name = os.path.splitext(fname)[0] + "_gradcam.png"
        save_path = os.path.join(OUTPUT_DIR, out_name)
        overlay_and_save(pil_img, mask_pred, pred_box, save_path)

        print(f"[{num_imgs}] {fname}")
        print(f"    pred_box = {pred_box}, gt_box = {gt_box}, status = {status}, IoU = {iou_print}")
        print(f"    saved -> {save_path}")

    Ploc = TP / (TP + FP) if (TP + FP) > 0 else 0.0
    Rloc = TP / (TP + FN) if (TP + FN) > 0 else 0.0
    mean_iou = float(np.mean(iou_list)) if iou_list else 0.0

    print(f"\n====== Localization Evaluation (ResNet18 + Grad-CAM) ======")
    print(f"Total images: {num_imgs}")
    print(f"TP: {TP}, FP: {FP}, FN: {FN}")
    print(f"P_loc = TP / (TP + FP) = {Ploc:.4f}")
    print(f"R_loc = TP / (TP + FN) = {Rloc:.4f}")
    print(f"Mean IoU over TP = {mean_iou:.4f}")


if __name__ == "__main__":
    run_folder()
