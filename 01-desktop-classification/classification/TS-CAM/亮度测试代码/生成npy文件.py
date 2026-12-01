# tscam_export_npy_folder.py
import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms

from models_vit_tscam_和vis相关 import TSCAM

# ========= 配置 =========
CKPT_PATH = r"D:\Study\classification\TS-CAM\ckpt_cls\AuroraBinary\deit_tscam_base_patch16_224_p2\ckpt\model_best.pth"
INPUT_DIR = r"D:\Study\classification\data\Aurora\loc_test"  # 输入图片根目录

# 输出 npy 目录
NPY_DIR_SMALL = r"D:\Study\classification\cam_output\npy_small"  # 保存低分辨率 CAM
NPY_DIR_FULL  = r"D:\Study\classification\cam_output\npy_full"   # 保存原图尺寸 CAM + mask

IMG_SIZE    = 224
NUM_CLASSES = 2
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
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name.lower().endswith(exts):
                full_path = os.path.join(dirpath, name)
                yield full_path


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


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

    vit_state = {k: v for k, v in vit_state.items() if not k.startswith("head.")}
    missing, unexpected = model.load_state_dict(vit_state, strict=False)
    print("[INFO] Loaded ViT weights.")
    print("  Missing keys:", missing)
    print("  Unexpected keys:", unexpected)

    model.to(DEVICE)
    model.eval()
    return model


# ======== 主流程：导出 npy ========
def run_export_npy():
    ensure_dir(NPY_DIR_SMALL)
    ensure_dir(NPY_DIR_FULL)

    transform = get_transform()
    model = load_tscam_from_vit_ckpt(CKPT_PATH)

    num = 0
    for img_path in iter_images(INPUT_DIR):
        num += 1
        fname = os.path.basename(img_path)
        stem = os.path.splitext(fname)[0]

        # 读取原图（用于保存 full-size cam 的尺寸）
        pil_img = Image.open(img_path).convert("RGB")
        W, H = pil_img.size

        # 前向
        x = transform(pil_img).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            logits, cams = model(x, return_cam=True)  # cams: [B, num_classes, h, w]

        # 选预测类别对应 CAM
        probs = F.softmax(logits, dim=-1)
        pred_cls = int(probs.argmax(dim=-1).item())

        cam_small = cams[0, pred_cls].detach().cpu().numpy().astype(np.float32)  # [h,w]

        # resize 到原图大小
        cam_full = cv2.resize(cam_small, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32)

        # 归一化到 [0,1]
        cmin, cmax = float(cam_full.min()), float(cam_full.max())
        if cmax > cmin:
            mask_norm = (cam_full - cmin) / (cmax - cmin)
        else:
            mask_norm = cam_full - cmin
        mask_norm = mask_norm.astype(np.float32)

        # 保存 npy（文件名带上 pred_cls，避免混淆）
        np.save(os.path.join(NPY_DIR_SMALL, f"{stem}_cls{pred_cls}_cam_small.npy"), cam_small)
        np.save(os.path.join(NPY_DIR_FULL,  f"{stem}_cls{pred_cls}_cam_full.npy"),  cam_full)
        np.save(os.path.join(NPY_DIR_FULL,  f"{stem}_cls{pred_cls}_mask_norm.npy"), mask_norm)

        print(f"[{num}] saved npy: {fname} (pred_cls={pred_cls})")

    print(f"\n[DONE] Exported {num} images to:")
    print("  ", NPY_DIR_SMALL)
    print("  ", NPY_DIR_FULL)


if __name__ == "__main__":
    run_export_npy()
