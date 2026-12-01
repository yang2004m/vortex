# # eval_loc_resnet_cam_vis_only.py
# # ResNet18 + 标准 CAM（不是 Grad-CAM）可视化脚本：只保存可视化，不做评估
#
# import os
# import cv2
# import numpy as np
# from PIL import Image
# import matplotlib.pyplot as plt
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torchvision import models, transforms
#
#
# # ===================== 配置区域 =====================
#
# CKPT_PATH = r"D:\Study\classification\result\aurora_resnet18\resnet_resnet18_aurora_20251212_173700_best.pth"
# IMG_DIR   = r"D:\Study\classification\data\实验需要的照片"
# OUTPUT_DIR = r"D:\Study\classification\实验需要结果\CAM"
#
# NUM_CLASSES = 2
# IMG_SIZE = 224
#
# # 只取最亮 top_ratio 的 CAM 部分做 bbox，越小框越小
# TOP_RATIO = 0.03
#
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#
#
# # ===================== 工具函数 =====================
#
# def get_transform():
#     mean = [0.485, 0.456, 0.406]
#     std  = [0.229, 0.224, 0.225]
#     return transforms.Compose([
#         transforms.Resize((IMG_SIZE, IMG_SIZE)),
#         transforms.ToTensor(),
#         transforms.Normalize(mean, std),
#     ])
#
#
# def iter_images(root):
#     exts = (".jpg", ".jpeg", ".png", ".bmp")
#     for name in sorted(os.listdir(root)):
#         if name.lower().endswith(exts):
#             yield os.path.join(root, name), name
#
#
# def ensure_dir_for_file(path):
#     folder = os.path.dirname(path)
#     os.makedirs(folder, exist_ok=True)
#
#
# def get_bbox_from_heatmap(mask_pred, top_ratio=0.15):
#     """
#     根据热力图取框：只保留最亮 top_ratio 比例的像素，再取最大连通域。
#     mask_pred: 归一化到 [0,1] 的 2D numpy 数组 (H, W)
#     返回: [x1, y1, x2, y2] 或 None
#     """
#     vals = mask_pred[mask_pred > 0]
#     if vals.size == 0:
#         return None
#
#     thr = np.quantile(vals, 1.0 - top_ratio)
#     binary = (mask_pred >= thr).astype(np.uint8)
#
#     kernel = np.ones((3, 3), np.uint8)
#     binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
#
#     contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     if not contours:
#         return None
#
#     c = max(contours, key=cv2.contourArea)
#     x, y, w_box, h_box = cv2.boundingRect(c)
#     return [x, y, x + w_box, y + h_box]
#
#
# def overlay_and_save(pil_img, mask_pred, pred_box, save_path):
#     """
#     原图 + 热力图 + 预测框(红) 保存
#     """
#     img = np.array(pil_img)  # H,W,3 RGB
#
#     vis = img.copy()
#     if pred_box is not None:
#         x1, y1, x2, y2 = map(int, pred_box)
#         # 这里 vis 是 RGB，但我们只是画纯色框；用 (255,0,0) 表示红
#         cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
#
#     heat = (mask_pred * 255).astype(np.uint8)
#     heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)   # BGR
#     heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)       # -> RGB
#
#     blend = (0.5 * vis + 0.5 * heat).astype(np.uint8)
#
#     fig, ax = plt.subplots(figsize=(6, 6))
#     ax.imshow(blend)
#     ax.axis("off")
#     plt.tight_layout()
#     ensure_dir_for_file(save_path)
#     fig.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0)
#     plt.close(fig)
#
#
# # ===================== ResNet + CAM 包装器 =====================
#
# class ResNetCAMWrapper(nn.Module):
#     """
#     标准 CAM（Class Activation Map）：
#     - 取最后一层卷积特征（layer4 的输出 fmap: [B,C,h,w]）
#     - 用分类器 fc 的权重 w_c 做加权求和：cam = sum_k (w_c,k * fmap_k)
#     注意：CAM 不需要反向传播，不需要梯度。
#     """
#     def __init__(self, backbone: nn.Module):
#         super().__init__()
#         self.model = backbone
#         self.target_layer = self.model.layer4
#
#         self.fmap = None
#         self._register_hook()
#
#     def _register_hook(self):
#         def fwd_hook(module, inp, out):
#             self.fmap = out
#         self.target_layer.register_forward_hook(fwd_hook)
#
#     @torch.no_grad()
#     def forward_cam(self, x):
#         """
#         返回:
#             cam_small: numpy [h,w]（未 resize）
#             logits: tensor [1,C]
#             pred_cls: int
#         """
#         self.model.eval()
#         self.fmap = None
#
#         logits = self.model(x)  # [1,C]
#         pred_cls = int(logits.argmax(dim=1).item())
#
#         fmap = self.fmap  # [1,Cf,h,w]
#         if fmap is None:
#             raise RuntimeError("Feature map is None. Hook failed?")
#
#         # fc.weight: [C, Cf]
#         fc_w = self.model.fc.weight  # device 同 fmap
#         w = fc_w[pred_cls].view(1, -1, 1, 1)  # [1,Cf,1,1]
#
#         cam = (fmap * w).sum(dim=1)  # [1,h,w]
#         cam = F.relu(cam)
#         cam_small = cam[0].detach().cpu().numpy()
#         return cam_small, logits, pred_cls
#
#
# def build_resnet_cam(ckpt_path):
#     backbone = models.resnet18(num_classes=NUM_CLASSES)
#
#     ckpt = torch.load(ckpt_path, map_location="cpu")
#     state = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
#
#     # 兼容 DataParallel: 去掉 "module."
#     fixed_state = {}
#     for k, v in state.items():
#         if k.startswith("module."):
#             fixed_state[k[len("module."):]] = v
#         else:
#             fixed_state[k] = v
#
#     missing, unexpected = backbone.load_state_dict(fixed_state, strict=False)
#     print(f"[INFO] Loaded ckpt: {ckpt_path}")
#     print("  missing:", missing)
#     print("  unexpected:", unexpected)
#
#     model = ResNetCAMWrapper(backbone)
#     model.to(DEVICE)
#     return model
#
#
# # ===================== 主流程（只可视化） =====================
#
# def run_folder():
#     os.makedirs(OUTPUT_DIR, exist_ok=True)
#     transform = get_transform()
#     model = build_resnet_cam(CKPT_PATH)
#
#     num_imgs = 0
#
#     for img_path, fname in iter_images(IMG_DIR):
#         num_imgs += 1
#         pil_img = Image.open(img_path).convert("RGB")
#         w0, h0 = pil_img.size
#
#         x = transform(pil_img).unsqueeze(0).to(DEVICE)
#
#         cam_small, logits, pred_cls = model.forward_cam(x)
#         cam_resized = cv2.resize(cam_small, (w0, h0))
#
#         # 归一化到 [0,1]
#         cmin, cmax = cam_resized.min(), cam_resized.max()
#         if cmax > cmin:
#             mask_pred = (cam_resized - cmin) / (cmax - cmin)
#         else:
#             mask_pred = cam_resized - cmin
#
#         pred_box = get_bbox_from_heatmap(mask_pred, top_ratio=TOP_RATIO)
#
#         out_name = os.path.splitext(fname)[0] + f"_cam_pred{pred_cls}.png"
#         save_path = os.path.join(OUTPUT_DIR, out_name)
#         overlay_and_save(pil_img, mask_pred, pred_box, save_path)
#
#         prob = float(F.softmax(logits, dim=-1)[0, pred_cls].detach().cpu().item())
#         print(f"[{num_imgs}] {fname} -> pred={pred_cls} prob={prob:.3f}  saved -> {save_path}")
#
#     print(f"\n[DONE] total saved: {num_imgs} -> {OUTPUT_DIR}")
#
#
# if __name__ == "__main__":
#     run_folder()


# eval_loc_resnet_cam_vis_only.py
# ResNet18 + 标准 CAM（不是 Grad-CAM）可视化脚本：只保存可视化，不做评估

# eval_loc_resnet_cam_vis_only_clean.py
# ResNet18 + 标准 CAM（不是 Grad-CAM）可视化脚本：只保存可视化，不做评估

# locate_heatmap_cam_or_gradcam.py
import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms


# ===================== 配置（只改这里） =====================
CKPT_PATH  = r"D:\Study\classification\result\aurora_resnet18\resnet_resnet18_aurora_20251212_173700_best.pth"
IMG_DIR    = r"D:\Study\classification\data\实验需要的照片"
OUTPUT_DIR = r"D:\Study\classification\实验需要结果\CAM2"

NUM_CLASSES = 2
IMG_SIZE = 224

METHOD = "gradcam"  # "cam" 或 "gradcam"

# 二分类通常定位正类=1；None=用pred_cls
TARGET_CLASS = 1

TOP_RATIO = 0.12        # 框大小：越小框越紧
VIS_ALPHA = 0.25         # 叠加透明度

USE_CIRCLE_MASK = True   # 圆形视场：只在圆内归一化/取框
CIRCLE_MARGIN = 0.05     # 圆半径缩一点点防边缘噪声

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ==========================================================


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
            yield os.path.join(root, name), name


def ensure_dir_for_file(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)


def make_circle_mask(h, w, margin=0.0):
    cy, cx = h / 2.0, w / 2.0
    r = min(h, w) * 0.5 * (1.0 - float(margin))
    yy, xx = np.ogrid[:h, :w]
    dist2 = (yy - cy) ** 2 + (xx - cx) ** 2
    return (dist2 <= r * r)


def normalize01(cam, valid_mask=None):
    cam = cam.astype(np.float32)
    cam = np.maximum(cam, 0.0)

    v = cam if valid_mask is None else cam[valid_mask]
    if v.size == 0:
        return np.zeros_like(cam, dtype=np.float32)

    vmin, vmax = float(v.min()), float(v.max())
    if vmax <= vmin + 1e-6:
        return np.zeros_like(cam, dtype=np.float32)

    out = (cam - vmin) / (vmax - vmin)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def get_bbox_from_heatmap(mask01, top_ratio=0.05, valid_mask=None):
    vals = mask01[(mask01 > 0) & (valid_mask if valid_mask is not None else True)]
    if vals.size == 0:
        return None

    thr = float(np.quantile(vals, 1.0 - top_ratio))
    binary = (mask01 >= thr).astype(np.uint8) * 255

    if valid_mask is not None:
        binary = binary * valid_mask.astype(np.uint8)

    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=1)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)
    return [x, y, x + w, y + h]


def overlay_and_save(pil_img, mask01, pred_box, save_path):
    img = np.array(pil_img)  # RGB

    vis = img.copy()
    if pred_box is not None:
        x1, y1, x2, y2 = map(int, pred_box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)  # RGB 红

    heat = (mask01 * 255).astype(np.uint8)
    heat = cv2.applyColorMap(heat, cv2.COLORMAP_JET)    # BGR
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)        # RGB

    blend = ((1 - VIS_ALPHA) * vis + VIS_ALPHA * heat).astype(np.uint8)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(blend)
    ax.axis("off")
    plt.tight_layout()
    ensure_dir_for_file(save_path)
    fig.savefig(save_path, dpi=200, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


# ===================== 模型与 CAM/Grad-CAM =====================

class ResNetCAMGradCAM(nn.Module):
    """
    同时支持 CAM 和 Grad-CAM：
    - hook layer4 输出 fmap
    - gradcam: 用 fmap 的梯度 GAP 得权重
    - cam: 用 fc.weight 做权重
    """
    def __init__(self, backbone):
        super().__init__()
        self.model = backbone
        self.target_layer = self.model.layer4

        self.fmap = None
        self.grads = None

        self.target_layer.register_forward_hook(self._fwd_hook)

    def _fwd_hook(self, module, inp, out):
        self.fmap = out
        if out.requires_grad:
            out.register_hook(self._bwd_hook)

    def _bwd_hook(self, grad):
        self.grads = grad

    def forward_cam_or_gradcam(self, x, method="cam", target_class=None):
        self.model.eval()
        self.fmap = None
        self.grads = None

        logits = self.model(x)  # [1,C]
        pred_cls = int(logits.argmax(dim=1).item())
        cam_cls = pred_cls if target_class is None else int(target_class)

        if method == "cam":
            with torch.no_grad():
                fmap = self.fmap  # [1,Cf,h,w]
                w = self.model.fc.weight[cam_cls].view(1, -1, 1, 1)  # [1,Cf,1,1]
                cam = (fmap * w).sum(dim=1)
                cam = F.relu(cam)
                return cam[0].detach().cpu().numpy(), logits, pred_cls, cam_cls

        elif method == "gradcam":
            # 需要梯度
            self.model.zero_grad(set_to_none=True)
            score = logits[0, cam_cls]
            score.backward(retain_graph=True)

            fmap = self.fmap
            grads = self.grads
            if fmap is None or grads is None:
                raise RuntimeError("Hook failed: fmap/grads is None")

            weights = grads.mean(dim=(2, 3), keepdim=True)  # [1,Cf,1,1]
            cam = (weights * fmap).sum(dim=1)
            cam = F.relu(cam)
            return cam[0].detach().cpu().numpy(), logits, pred_cls, cam_cls

        else:
            raise ValueError('method must be "cam" or "gradcam"')


def build_model(ckpt_path):
    backbone = models.resnet18(num_classes=NUM_CLASSES)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("model_state", ckpt.get("state_dict", ckpt))

    fixed = {}
    for k, v in state.items():
        fixed[k[len("module."):]] = v if k.startswith("module.") else v

    missing, unexpected = backbone.load_state_dict(fixed, strict=False)
    print(f"[INFO] Loaded ckpt: {ckpt_path}")
    print("  missing:", missing)
    print("  unexpected:", unexpected)

    model = ResNetCAMGradCAM(backbone).to(DEVICE)
    return model


# ===================== 主流程 =====================

def run_folder():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    transform = get_transform()
    model = build_model(CKPT_PATH)

    n = 0
    for img_path, fname in iter_images(IMG_DIR):
        n += 1
        pil_img = Image.open(img_path).convert("RGB")
        w0, h0 = pil_img.size

        x = transform(pil_img).unsqueeze(0).to(DEVICE)

        cam_small, logits, pred_cls, cam_cls = model.forward_cam_or_gradcam(
            x, method=METHOD, target_class=TARGET_CLASS
        )

        cam_resized = cv2.resize(cam_small, (w0, h0), interpolation=cv2.INTER_CUBIC)

        valid_mask = None
        if USE_CIRCLE_MASK:
            valid_mask = make_circle_mask(h0, w0, margin=CIRCLE_MARGIN)

        mask01 = normalize01(cam_resized, valid_mask=valid_mask)

        pred_box = get_bbox_from_heatmap(mask01, top_ratio=TOP_RATIO, valid_mask=valid_mask)

        out_name = os.path.splitext(fname)[0] + f"_{METHOD}_pred{pred_cls}_cam{cam_cls}.png"
        save_path = os.path.join(OUTPUT_DIR, out_name)
        overlay_and_save(pil_img, mask01, pred_box, save_path)

        prob = float(F.softmax(logits, dim=-1)[0, pred_cls].detach().cpu().item())
        print(f"[{n}] {fname} -> pred={pred_cls} prob={prob:.3f} method={METHOD} cam_cls={cam_cls}  saved -> {save_path}")

    print(f"\n[DONE] {n} images saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    run_folder()
