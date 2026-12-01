# tscam_locate_folder_vis_only.py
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
CKPT_PATH   = r"D:\Study\classification\TS-CAM\ckpt_cls\AuroraBinary\deit_tscam_base_patch16_224_p2\ckpt\model_best.pth"
INPUT_DIR   = r"D:\Study\classification\data\实验需要的照片"          # 输入图片根目录
OUTPUT_DIR  = r"D:\Study\classification\实验需要结果\P2"          # 输出可视化根目录

IMG_SIZE    = 224
NUM_CLASSES = 2

# 只保留 CAM 中最亮的 top_ratio 部分来取框，值越小框越小
TOP_RATIO   = 0.05   # 例如 0.10 = 最亮 10% 像素，觉得框大就再减小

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

    thr = np.quantile(vals, 1.0 - top_ratio)   # 比如 0.97 分位 = 最亮 3%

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


# ======== 主流程：只做定位可视化 ========
def run_folder():
    transform = get_transform()
    model = load_tscam_from_vit_ckpt(CKPT_PATH)

    num_imgs = 0
    for img_path, rel in iter_images(INPUT_DIR):
        num_imgs += 1

        # 输出路径：保持原目录结构，并在文件名后加 _tscam.png
        save_name = os.path.splitext(rel)[0] + "_tscam1.png"
        save_path = os.path.join(OUTPUT_DIR, save_name)

        pil_img = Image.open(img_path).convert("RGB")
        x = transform(pil_img).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits, cams = model(x, return_cam=True)

        probs = F.softmax(logits, dim=-1)
        pred_cls = int(probs.argmax(dim=-1).item())

        cam = cams[0, pred_cls].detach().cpu().numpy()
        cam_resized = cv2.resize(cam, pil_img.size)  # (W,H) for cv2 -> ok

        cmin, cmax = cam_resized.min(), cam_resized.max()
        if cmax > cmin:
            mask_pred = (cam_resized - cmin) / (cmax - cmin)
        else:
            mask_pred = cam_resized - cmin

        # 预测框
        pred_box = get_bbox_from_heatmap(mask_pred, top_ratio=TOP_RATIO)

        overlay_and_save(pil_img, mask_pred, pred_box, save_path)
        fname = os.path.basename(img_path)
        print(f"[{num_imgs}] {fname} -> saved: {save_path}")

    print(f"\nDone. Processed {num_imgs} images.")
    print(f"Output dir: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_folder()



