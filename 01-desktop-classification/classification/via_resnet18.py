# -*- coding: utf-8 -*-
"""
用 ResNet + CAM / Grad-CAM 在 CIFAR10 上可视化热力图并画红色预测框
只生成一张图：原图 + 热力图 + 红色预测框

使用方法：
  1. 改下面 CONFIG 那一段里的路径
  2. python this_script.py
"""

import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import models, transforms, datasets

import matplotlib
matplotlib.use("Agg")  # 避免无显示环境报错
import matplotlib.pyplot as plt


# ==============================
#           CONFIG
# ==============================

# CIFAR10 的 ImageFolder 根目录（下面有 airplane / automobile / ...）
DATA_DIR = r"D:\Study\classification\data\Aurora\val"

# 训练好的 ResNet 权重
MODEL_PATH = r"D:\Study\classification\result\aurora_resnet18\resnet_resnet18_aurora_20251212_173700_best.pth"

# 输出可视化图片保存目录
OUT_DIR = r"D:\Study\classification\cam_output\aurora_cam(resnet+cam的训练)"

# ResNet 结构与类别数
ARCH = "resnet18"          # 'resnet18' or 'resnet50'
NUM_CLASSES = 2

# 生成哪些方法
USE_CAM = True
USE_GRADCAM = False         # True: Grad-CAM；两者都 True 就都生成

# 其它参数
BATCH_SIZE = 32
NUM_WORKERS = 4
THR_BBOX = 0.25            # 生成框用的 mask 阈值（0~1）


# ==============================
#   1. 预处理 & 模型加载
# ==============================

def build_transform():
    """ImageNet 风格预处理"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def load_resnet(model_path, num_classes, device, arch="resnet18"):
    """加载训练好的 ResNet 分类模型"""
    if arch == "resnet18":
        model = models.resnet18(pretrained=False)
    elif arch == "resnet50":
        model = models.resnet50(pretrained=False)
    else:
        raise ValueError(f"Unsupported arch: {arch}")

    # 修改最后一层
    model.fc = nn.Linear(model.fc.in_features, num_classes)

    state = torch.load(model_path, map_location="cpu")
    # 兼容 {'state_dict': ...} 或 DataParallel 的 'module.' 前缀
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    new_state = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[7:]
        new_state[k] = v

    model.load_state_dict(new_state, strict=False)
    model.to(device)
    model.eval()
    return model


# ==============================
#        2. CAM / Grad-CAM
# ==============================

class ResNetCAMExtractor:
    """
    用 ResNet 最后一层 feature map + fc 权重做标准 CAM
    """
    def __init__(self, model, target_layer_name="layer4"):
        self.model = model
        self.model.eval()

        self.feature_maps = None

        def fw_hook(module, inp, out):
            self.feature_maps = out.detach()

        modules = dict(self.model.named_modules())
        if target_layer_name not in modules:
            raise ValueError(f"No layer named {target_layer_name}")
        modules[target_layer_name].register_forward_hook(fw_hook)

        # fc 权重 [num_classes, C]
        self.fc_weights = self.model.fc.weight.detach().cpu().numpy()

    def __call__(self, logits, class_idx=None):
        """
        logits: [B, num_classes] 当前 forward 的输出
        返回: cams, shape [B, H, W], numpy, 已归一化到[0,1]
        """
        feat = self.feature_maps           # [B, C, H, W]
        b, c, h, w = feat.shape
        feat_np = feat.cpu().numpy().reshape(b, c, -1)   # [B, C, H*W]

        if class_idx is None:
            class_idx = logits.argmax(dim=1)  # [B]
        class_idx = class_idx.cpu().numpy()

        cams = []
        for i in range(b):
            w_ci = self.fc_weights[class_idx[i]]        # [C]
            cam = np.dot(w_ci, feat_np[i])              # [H*W]
            cam = cam.reshape(h, w)
            cam = cam - cam.min()
            if cam.max() > 0:
                cam = cam / cam.max()
            cams.append(cam)
        cams = np.stack(cams, axis=0)                   # [B, H, W]
        return cams


class GradCAM:
    """标准 Grad-CAM"""
    def __init__(self, model, target_layer_name="layer4", device=None):
        self.model = model
        self.model.eval()
        self.device = device if device is not None else next(model.parameters()).device

        modules = dict(self.model.named_modules())
        if target_layer_name not in modules:
            raise ValueError(f"Cannot find layer {target_layer_name} in model.")
        target_layer = modules[target_layer_name]

        self.activations = None
        self.gradients = None

        def forward_hook(module, inp, out):
            self.activations = out

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0]

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_backward_hook(backward_hook)

    def __call__(self, x, class_idx=None, gamma=3.0):
        """
        x: [B, C, H, W]
        返回: cams [B, H, W] (numpy, 0~1), probs, class_idx
        """
        x = x.to(self.device)

        self.model.zero_grad()
        logits = self.model(x)                     # [B, num_classes]
        probs = F.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = probs.argmax(dim=1)        # [B]

        cams = []
        for i in range(x.size(0)):
            score = logits[i, class_idx[i]]
            self.model.zero_grad()
            score.backward(retain_graph=True)

            activations = self.activations[i:i+1]  # [1, C, H, W]
            gradients = self.gradients[i:i+1]      # [1, C, H, W]

            alpha = gradients.mean(dim=(2, 3), keepdim=True)          # [1, C, 1, 1]
            weighted = (alpha * activations).sum(dim=1, keepdim=True) # [1, 1, H, W]

            cam = torch.relu(weighted)[0, 0]      # [H, W]
            cam = cam - cam.min()
            if cam.max() > 0:
                cam = cam / cam.max()
            cam = cam ** gamma                     # 让中间更亮
            cams.append(cam.detach().cpu().numpy())

        cams = np.stack(cams, axis=0)              # [B, H, W]
        return cams, probs.detach().cpu(), class_idx.detach().cpu()


# ==============================
#  3. 生成 bbox + 叠加热力图
# ==============================

def get_bbox_from_mask(mask_01, thr=0.25):
    """
    根据 0~1 的 mask 直接算外接框：
      - 阈值：mask >= thr
      - 对正样本像素取 min/max 得到 bbox
    返回： (x1, y1, x2, y2) 或 None
    """
    bin_mask = mask_01 >= thr
    ys, xs = np.where(bin_mask)

    if len(xs) == 0:
        return None

    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())

    # 稍微给点 padding
    pad = 2
    h, w = mask_01.shape
    x1 = max(x1 - pad, 0)
    y1 = max(y1 - pad, 0)
    x2 = min(x2 + pad, w - 1)
    y2 = min(y2 + pad, h - 1)

    return (x1, y1, x2, y2)


def make_heatmap_with_box(im_pil, mask_01, thr=0.25):
    """
    返回：
      vis_img: 原图 + 热力图 + 红框 的 RGB uint8
      bbox   : (x1, y1, x2, y2) 或 None
    """
    im_np = np.array(im_pil).astype(np.float32)     # [H, W, 3], RGB
    H, W = im_np.shape[:2]

    # resize 到原图大小
    mask = cv2.resize(mask_01, (W, H), interpolation=cv2.INTER_LINEAR)

    # 归一化到 0~1
    m_min, m_max = mask.min(), mask.max()
    if m_max > m_min:
        mask = (mask - m_min) / (m_max - m_min)
    else:
        mask = np.zeros_like(mask)

    # 预测框
    bbox = get_bbox_from_mask(mask, thr=thr)

    # 生成热力图并融合
    heatmap_bgr = cv2.applyColorMap((mask * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB).astype(np.float32)

    blend = (0.4 * im_np + 0.6 * heatmap_rgb).astype(np.uint8)

    # 画红色框（注意 cv2 是 BGR 顺序）
    if bbox is not None:
        x1, y1, x2, y2 = bbox
        cv2.rectangle(blend, (x1, y1), (x2, y2), (0, 0, 255), 2)

    return blend, bbox


def save_heatmap_with_box(vis_img, out_path):
    """保存一张热力图 + 红框"""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.figure(figsize=(3, 3))
    plt.imshow(vis_img)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight", pad_inches=0)
    plt.close()


# ==============================
#              MAIN
# ==============================

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 数据集
    transform = build_transform()
    dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
    loader = DataLoader(dataset,
                        batch_size=BATCH_SIZE,
                        shuffle=False,
                        num_workers=NUM_WORKERS)

    class_names = dataset.classes
    print("Classes:", class_names)

    # 模型
    model = load_resnet(MODEL_PATH, NUM_CLASSES, device, arch=ARCH)

    cam_extractor = ResNetCAMExtractor(model, target_layer_name="layer4") if USE_CAM else None
    grad_cam = GradCAM(model, target_layer_name="layer4", device=device) if USE_GRADCAM else None

    model.eval()

    for batch_idx, (imgs, labels) in enumerate(loader):
        imgs = imgs.to(device)

        # 先做一个 no_grad forward 拿预测类别，并触发 CAM 的 feature_map
        with torch.no_grad():
            logits = model(imgs)                     # [B, num_classes]
            preds = logits.argmax(dim=1)            # [B]

            if cam_extractor is not None:
                cams_cam = cam_extractor(logits, class_idx=preds)   # [B, h, w]
            else:
                cams_cam = None

        # 再做 Grad-CAM（需要梯度）
        if grad_cam is not None:
            cams_gc, _, _ = grad_cam(imgs, class_idx=preds, gamma=3.0)
        else:
            cams_gc = None

        # 逐张保存
        for i in range(imgs.size(0)):
            idx_global = batch_idx * BATCH_SIZE + i
            if idx_global >= len(dataset):
                break

            path, _ = dataset.samples[idx_global]
            im = Image.open(path).convert("RGB")
            base_name = Path(path).stem
            cls_name = class_names[preds[i].item()]

            # CAM
            if cams_cam is not None:
                cam_map = cams_cam[i]             # 0~1
                vis_img, bbox = make_heatmap_with_box(im, cam_map, thr=THR_BBOX)
                out_path = os.path.join(
                    OUT_DIR,
                    f"{base_name}_CAM_{cls_name}.png"
                )
                save_heatmap_with_box(vis_img, out_path)

            # Grad-CAM
            if cams_gc is not None:
                cam_map = cams_gc[i]
                vis_img, bbox = make_heatmap_with_box(im, cam_map, thr=THR_BBOX)
                out_path = os.path.join(
                    OUT_DIR,
                    f"{base_name}_GradCAM_{cls_name}.png"
                )
                save_heatmap_with_box(vis_img, out_path)

        if (batch_idx + 1) % 10 == 0:
            print(f"Processed {batch_idx + 1}/{len(loader)} batches")

    print("All done! Visualizations saved to:", OUT_DIR)


if __name__ == "__main__":
    main()
