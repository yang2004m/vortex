# tscam_locate_folder_vis_only_catr440.py  (AuroraCATR 440x440, 1-ch)
import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from torchvision import transforms

# ✅ 导入你的模型工厂函数
from VIT.models.CATR import aurora_catr_440_p22


# ========= 配置 =========
CKPT_PATH   = r"D:\Study\classification\CATR\result\model_best.pth"
INPUT_DIR   = r"D:\Study\classification\data\Aurora\loc_test"
OUTPUT_DIR  = r"D:\Study\classification\合理结果\catr"

IMG_SIZE    = 224
NUM_CLASSES = 2

TOP_RATIO   = 0.06         # CAM最亮像素比例（越小框越小）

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
            color=(255, 0, 0), thickness=2   # ✅ 红框（RGB）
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


# ======== 正确加载 CATR checkpoint ========
def load_catr_from_ckpt(ckpt_path):
    model = aurora_catr_440_p22(pretrained=False)  # 你现在实际是 img_size=224, patch=16, embed=384

    ckpt = torch.load(ckpt_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    else:
        state = ckpt

    # 1) 清理 key：去 module./丢 loss
    cleaned = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("module."):
            nk = nk[len("module."):]
        if nk.startswith("loss_ce.") or nk.startswith("criterion.") or nk.startswith("loss_"):
            continue
        cleaned[nk] = v
    state = cleaned

    msd = model.state_dict()

    # --------- A) patch_embed.proj.weight: [384,3,16,16] -> [384,1,16,16] ----------
    k = "patch_embed.proj.weight"
    if k in state and k in msd:
        sw, tw = state[k], msd[k]
        if sw.shape != tw.shape:
            if sw.ndim == 4 and tw.ndim == 4 and sw.shape[0] == tw.shape[0] and sw.shape[2:] == tw.shape[2:]:
                if sw.shape[1] == 3 and tw.shape[1] == 1:
                    state[k] = sw.mean(dim=1, keepdim=True)
                    print("[ADAPT] patch_embed.proj.weight: 3->1 by mean")
                elif sw.shape[1] == 1 and tw.shape[1] == 3:
                    state[k] = sw.repeat(1, 3, 1, 1) / 3.0
                    print("[ADAPT] patch_embed.proj.weight: 1->3 by repeat/3")

    # --------- B) head.weight: conv [2,384,3,3] -> linear [2,384] ----------
    k = "head.weight"
    if k in state and k in msd:
        sw, tw = state[k], msd[k]
        if sw.shape != tw.shape:
            if sw.ndim == 4 and tw.ndim == 2 and sw.shape[0] == tw.shape[0] and sw.shape[1] == tw.shape[1]:
                state[k] = sw.mean(dim=(2, 3))
                print("[ADAPT] head.weight: conv(3x3) -> linear by spatial mean")

    # head.bias 通常一致，不一致就跳过即可
    # ----------------------------------------------------------------------

    # --------- C) block_catconv.weight: in_ch 9 -> 12（补零） ----------
    k = "block_catconv.weight"
    if k in state and k in msd:
        sw, tw = state[k], msd[k]
        if sw.shape != tw.shape:
            if sw.ndim == 4 and tw.ndim == 4 and sw.shape[0] == tw.shape[0] and sw.shape[2:] == tw.shape[2:]:
                src_in, tgt_in = sw.shape[1], tw.shape[1]
                if src_in < tgt_in:
                    pad = torch.zeros((sw.shape[0], tgt_in - src_in, sw.shape[2], sw.shape[3]),
                                      dtype=sw.dtype)
                    state[k] = torch.cat([sw, pad], dim=1)
                    print(f"[ADAPT] block_catconv.weight: in {src_in}->{tgt_in} by zero-pad")
                else:
                    state[k] = sw[:, :tgt_in, :, :]
                    print(f"[ADAPT] block_catconv.weight: in {src_in}->{tgt_in} by slice")
    # ----------------------------------------------------------------------

    # 2) 只加载“同名且 shape 一致”的参数，避免任何 mismatch 报错
    filtered = {}
    skipped = []
    for k, v in state.items():
        if k in msd and msd[k].shape == v.shape:
            filtered[k] = v
        else:
            if k in msd:
                skipped.append((k, tuple(v.shape), tuple(msd[k].shape)))

    msg = model.load_state_dict(filtered, strict=False)
    print("[INFO] Loaded ckpt:", ckpt_path)
    print("  missing:", msg.missing_keys)
    print("  unexpected:", msg.unexpected_keys)
    if skipped:
        print(f"[WARN] skipped {len(skipped)} mismatched keys (first 10):")
        for it in skipped[:10]:
            print("   ", it)

    model.to(DEVICE).eval()
    return model



# ======== 主流程：只做定位可视化 ========
def run_folder():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    transform = get_transform()
    model = load_catr_from_ckpt(CKPT_PATH)

    num_imgs = 0
    for img_path, rel in iter_images(INPUT_DIR):
        num_imgs += 1
        save_name = os.path.splitext(rel)[0] + "_cam.png"
        save_path = os.path.join(OUTPUT_DIR, save_name)

        # ✅ 可视化用 RGB 原图
        pil_vis = Image.open(img_path).convert("RGB")

        # ✅ 模型输入：transform 内会转灰度1通道并 resize 到 440
        x = transform(pil_vis).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            out = model(x, return_cam=True)

        # 兼容返回形式
        if isinstance(out, (tuple, list)) and len(out) >= 2:
            logits, cams = out[0], out[1]
        else:
            print(f"[{num_imgs}] {os.path.basename(img_path)} -> model output has no cams, skip.")
            continue

        probs = F.softmax(logits, dim=-1)
        pred_cls = int(probs.argmax(dim=-1).item())

        # cams: (B, 2, gh, gw) 取预测类别那张
        cam = cams[0, pred_cls].detach().cpu().numpy()

        # resize 到原图尺寸 (W,H)
        cam_resized = cv2.resize(cam, pil_vis.size, interpolation=cv2.INTER_CUBIC)

        # 归一化到 [0,1]
        cmin, cmax = cam_resized.min(), cam_resized.max()
        if cmax > cmin:
            mask_pred = (cam_resized - cmin) / (cmax - cmin)
        else:
            mask_pred = np.zeros_like(cam_resized, dtype=np.float32)

        # 预测框
        pred_box = get_bbox_from_heatmap(mask_pred, top_ratio=TOP_RATIO)

        overlay_and_save(pil_vis, mask_pred, pred_box, save_path)

        fname = os.path.basename(img_path)
        prob = float(probs[0, pred_cls].detach().cpu().item())
        print(f"[{num_imgs}] {fname} -> pred={pred_cls} prob={prob:.3f} saved: {save_path}")

    print(f"\n[DONE] Processed {num_imgs} images.")
    print(f"Output dir: {OUTPUT_DIR}")


if __name__ == "__main__":
    run_folder()
