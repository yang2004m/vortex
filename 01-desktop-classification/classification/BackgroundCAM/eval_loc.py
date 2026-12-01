# bgcam_attention_and_locate_folder.py
# 只做：生成注意力图（mix/obj/bg） + 从CAM取一个定位框 + 保存结果到输出文件夹
# 不计算任何指标、不需要 box.txt

# import os
# import cv2
# import torch
# import numpy as np
# from PIL import Image
# import torch.nn.functional as F
# from torchvision import transforms
#
# from network import WSOLSystem  # 来自你给的代码（含 generate_cam/on_predict_start）:contentReference[oaicite:1]{index=1}
#
#
# # ===================== 你只改这里 =====================
# CKPT_PATH  = r"D:\Study\classification\BackgroundCAM\ckpt_cls\AuroraBinary\backgroundcam_wsolsystem_resnet50_SEED26_BS32_2025-12-23-22-12\ckpt\model_best.pth"
# INPUT_DIR  = r"D:\Study\classification\data\实验需要的照片"
# OUTPUT_DIR = r"D:\Study\classification\BackgroundCAM\cam_out"
#
# BACKBONE   = "resnet50"
# MEA_M_DIM  = 60
# NUM_CLASSES = 2
#
# IMG_SIZE   = 224
#
# # 框从 CAM 取：保留最亮 top_ratio（越小框越小）
# TOP_RATIO  = 0.10
#
# # 框用哪张 CAM： "obj"（推荐） / "mix" / "bg"
# BOX_FROM   = "obj"
# # ======================================================
#
# DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
#
#
# def ensure_dir(p): os.makedirs(p, exist_ok=True)
#
#
# def iter_images(root):
#     exts = (".jpg", ".jpeg", ".png", ".bmp")
#     for dirpath, _, filenames in os.walk(root):
#         for name in filenames:
#             if name.lower().endswith(exts):
#                 full = os.path.join(dirpath, name)
#                 rel = os.path.relpath(full, root)
#                 yield full, rel
#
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
# def load_model(ckpt_path):
#     model = WSOLSystem(
#         backbone=BACKBONE,
#         mea_m_dim=MEA_M_DIM,
#         class_num=NUM_CLASSES,
#         lr=1.7e-4,  # 避免你代码里默认 lr=1.7e1-4 的坑:contentReference[oaicite:2]{index=2}
#         num_workers=0,
#         max_epoch=1,
#         lmbda1=1.0, lmbda2=0.3, lmbda3=0.3, lmbda4=0.2
#     )
#
#     ckpt = torch.load(ckpt_path, map_location="cpu")
#     state = ckpt.get("state_dict", ckpt)
#
#     cleaned = {}
#     for k, v in state.items():
#         nk = k
#         if nk.startswith("model."):
#             nk = nk[len("model."):]
#         if nk.startswith("module."):
#             nk = nk[len("module."):]
#         cleaned[nk] = v
#
#     missing, unexpected = model.load_state_dict(cleaned, strict=False)
#     print("[INFO] Loaded ckpt.")
#     print("  Missing keys:", missing)
#     print("  Unexpected keys:", unexpected)
#
#     model.to(DEVICE).eval()
#
#     # 让 weight_softmax_o/b + hook 初始化（虽然我们不依赖 hook，但 weight_softmax 需要）:contentReference[oaicite:3]{index=3}
#     model.on_predict_start()
#     return model
#
#
# def normalize01(u8_img):
#     """uint8(0..255)->float(0..1)"""
#     return u8_img.astype(np.float32) / 255.0
#
#
# def get_bbox_from_heatmap(mask01, top_ratio=0.10):
#     """
#     mask01: float32 [0,1], HxW
#     取最亮 top_ratio 区域 -> 最大连通域 bbox
#     """
#     vals = mask01[mask01 > 0]
#     if vals.size == 0:
#         return None
#
#     thr = np.quantile(vals, 1.0 - top_ratio)
#     binary = (mask01 >= thr).astype(np.uint8)
#
#     kernel = np.ones((3, 3), np.uint8)
#     binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
#
#     contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#     if not contours:
#         return None
#
#     c = max(contours, key=cv2.contourArea)
#     x, y, w, h = cv2.boundingRect(c)
#     return [int(x), int(y), int(x + w), int(y + h)]
#
#
# def overlay_cam(img_bgr, cam01, alpha=0.35):
#     cam_u8 = (cam01 * 255.0).clip(0, 255).astype(np.uint8)
#     heat = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
#     out = cv2.addWeighted(img_bgr, 1.0 - alpha, heat, alpha, 0)
#     return out
#
#
# @torch.no_grad()
# def infer_cam_dict(model, pil_img):
#     """
#     生成 cam_dict（mix/obj/bg）：
#     - feature_conv 用 backbone 输出（不依赖 hook，更稳）
#     - outsize 按原实现传 (H,W)，内部会 resize(size[1], size[0]):contentReference[oaicite:4]{index=4}
#     """
#     x = get_transform()(pil_img).unsqueeze(0).to(DEVICE)
#
#     feature_conv = model.backbone(x)  # [1,C,h,w]
#
#     zo = model.mea_o(feature_conv)
#     logits = model.cls_o(zo)
#     pred_cls = int(F.softmax(logits, dim=-1).argmax(dim=-1).item())
#
#     H, W = pil_img.size[1], pil_img.size[0]
#     # 原作者内部又包了一层 list：class_idx=[class_idx]，这里按它的写法传 list 更稳:contentReference[oaicite:5]{index=5}
#     cam_dict = model.generate_cam(feature_conv, [pred_cls], outsize=(H, W))
#     return pred_cls, cam_dict
#
#
# def save_all(pil_img, cam_dict, pred_box, save_dir, base_name):
#     """
#     输出：
#       base_mix.png / base_obj.png / base_bg.png / base_loc.png
#     """
#     img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
#
#     cam_mix01 = normalize01(cam_dict["mix"][0])
#     cam_obj01 = normalize01(cam_dict["obj"][0])
#     cam_bg01  = normalize01(cam_dict["bg"][0])
#
#     out_mix = overlay_cam(img_bgr, cam_mix01, alpha=0.35)
#     out_obj = overlay_cam(img_bgr, cam_obj01, alpha=0.35)
#     out_bg  = overlay_cam(img_bgr, cam_bg01,  alpha=0.35)
#
#     # loc 图：用 BOX_FROM 对应 CAM 做 overlay，并画 bbox
#     cam_for_loc = {"mix": cam_mix01, "obj": cam_obj01, "bg": cam_bg01}[BOX_FROM]
#     out_loc = overlay_cam(img_bgr, cam_for_loc, alpha=0.35)
#     if pred_box is not None:
#         x1, y1, x2, y2 = pred_box
#         cv2.rectangle(out_loc, (x1, y1), (x2, y2), (255, 0, 255), 2)
#
#     ensure_dir(save_dir)
#     cv2.imwrite(os.path.join(save_dir, base_name + "_mix.png"), out_mix)
#     cv2.imwrite(os.path.join(save_dir, base_name + "_obj.png"), out_obj)
#     cv2.imwrite(os.path.join(save_dir, base_name + "_bg.png"),  out_bg)
#     cv2.imwrite(os.path.join(save_dir, base_name + "_loc.png"), out_loc)
#
#     # 额外：保存灰度cam，方便你确认是否为全0
#     cv2.imwrite(os.path.join(save_dir, base_name + "_mix_gray.png"), cam_dict["mix"][0])
#     cv2.imwrite(os.path.join(save_dir, base_name + "_obj_gray.png"), cam_dict["obj"][0])
#     cv2.imwrite(os.path.join(save_dir, base_name + "_bg_gray.png"),  cam_dict["bg"][0])
#
#
# def main():
#     model = load_model(CKPT_PATH)
#
#     for i, (img_path, rel) in enumerate(iter_images(INPUT_DIR), 1):
#         pil_img = Image.open(img_path).convert("RGB")
#         pred_cls, cam_dict = infer_cam_dict(model, pil_img)
#
#         cam_mix01 = normalize01(cam_dict["mix"][0])
#         cam_obj01 = normalize01(cam_dict["obj"][0])
#         cam_bg01  = normalize01(cam_dict["bg"][0])
#
#         # bbox 从哪张 CAM 取
#         if BOX_FROM == "mix":
#             mask_for_box = cam_mix01
#         elif BOX_FROM == "bg":
#             mask_for_box = cam_bg01
#         else:
#             mask_for_box = cam_obj01  # 推荐
#
#         pred_box = get_bbox_from_heatmap(mask_for_box, top_ratio=TOP_RATIO)
#
#         # 输出目录按输入相对路径保持层级
#         save_subdir = os.path.join(OUTPUT_DIR, os.path.dirname(rel))
#         base_name = os.path.splitext(os.path.basename(rel))[0]
#
#         save_all(pil_img, cam_dict, pred_box, save_subdir, base_name)
#
#         print(f"[{i}] saved: {rel}  pred_cls={pred_cls}  box={pred_box}")
#
#     print(f"\nDone. Results saved to: {OUTPUT_DIR}")
#
#
# if __name__ == "__main__":
#     main()

# bgcam_attention_bgthreshold_boxes.py
# 生成注意力图（mix/obj/bg）+ 用“背景图(bg CAM)阈值”做框定位（多框）
# 不计算指标、不需要 box.txt

import os
import cv2
import torch
import numpy as np
from PIL import Image
import torch.nn.functional as F
from torchvision import transforms

from network import WSOLSystem  # 你的 BackgroundCAM/WSOLSystem（含 generate_cam / on_predict_start）


# ===================== 你只改这里 =====================
CKPT_PATH  = r"D:\Study\classification\BackgroundCAM\ckpt_cls\AuroraBinary\backgroundcam_wsolsystem_resnet50_SEED26_BS32_2025-12-23-22-12\ckpt\model_best.pth"
INPUT_DIR  = r"D:\Study\classification\data\Aurora\loc_test"
OUTPUT_DIR = r"D:\Study\classification\a_correct_result\bcam"

BACKBONE    = "resnet50"
MEA_M_DIM   = 60
NUM_CLASSES = 2
IMG_SIZE    = 224

# --- 背景阈值定位参数（核心要调这几个） ---
# 模式1：固定阈值（推荐先用 fixed，直观）
BG_THR_MODE = "fixed"      # "fixed" or "quantile"
BG_THR      = 0.75         # fixed模式下生效：bg_cam01 >= BG_THR 认为是“背景区域”

# 模式2：分位数阈值（更自适应）
BG_Q        = 0.95         # quantile模式下：阈值=bg_cam01 的 90% 分位

# 连通域过滤：太小的块不要
MIN_AREA    = 200          # 连通域面积阈值（像素），太小就丢
MAX_BOXES   = 1           # 最多画几个框（按面积从大到小）
MORPH_K     = 3            # 形态学核大小（3/5/7）
MORPH_ITERS = 1            # 形态学迭代次数

# 画框设置
DRAW_BOX_ON = "bg"         # 在哪张叠加图上画框： "bg" / "mix" / "obj"
# ======================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def ensure_dir(p): os.makedirs(p, exist_ok=True)


def iter_images(root):
    exts = (".jpg", ".jpeg", ".png", ".bmp")
    for dirpath, _, filenames in os.walk(root):
        for name in filenames:
            if name.lower().endswith(exts):
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, root)
                yield full, rel


def get_transform():
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def load_model(ckpt_path):
    model = WSOLSystem(
        backbone=BACKBONE,
        mea_m_dim=MEA_M_DIM,
        class_num=NUM_CLASSES,
        lr=1.7e-4,  # 避免你实现里默认 lr 写错
        num_workers=0,
        max_epoch=1,
        lmbda1=1.0, lmbda2=0.3, lmbda3=0.3, lmbda4=0.2
    )

    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)

    cleaned = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("model."):
            nk = nk[len("model."):]
        if nk.startswith("module."):
            nk = nk[len("module."):]
        cleaned[nk] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print("[INFO] Loaded ckpt.")
    print("  Missing keys:", missing)
    print("  Unexpected keys:", unexpected)

    model.to(DEVICE).eval()

    # generate_cam 需要 weight_softmax_o/b，就绪一下
    if hasattr(model, "on_predict_start"):
        model.on_predict_start()

    return model


def cam_u8_to01(cam_u8):
    return cam_u8.astype(np.float32) / 255.0


def overlay_cam(img_bgr, cam01, alpha=0.35):
    cam_u8 = (cam01 * 255.0).clip(0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(cam_u8, cv2.COLORMAP_JET)
    out = cv2.addWeighted(img_bgr, 1.0 - alpha, heat, alpha, 0)
    return out


@torch.no_grad()
def infer_cam_dict(model, pil_img):
    """
    生成 cam_dict（mix/obj/bg）
    - 用 backbone 输出 feature_conv（不依赖 hook）
    - outsize 按原作者实现传 (H,W)，内部会 resize(size[1], size[0])
    """
    x = get_transform()(pil_img).unsqueeze(0).to(DEVICE)

    feature_conv = model.backbone(x)  # [1,C,h,w]

    zo = model.mea_o(feature_conv)
    logits = model.cls_o(zo)
    pred_cls = int(F.softmax(logits, dim=-1).argmax(dim=-1).item())

    H, W = pil_img.size[1], pil_img.size[0]
    # 有的实现喜欢 class_idx 是 list
    try:
        cam_dict = model.generate_cam(feature_conv, [pred_cls], outsize=(H, W))
    except Exception:
        cam_dict = model.generate_cam(feature_conv, pred_cls, outsize=(H, W))

    return pred_cls, cam_dict


def bg_threshold_to_boxes(bg01):
    """
    bg01: float32 [0,1], HxW
    返回：boxes(list) 每个 [x1,y1,x2,y2]，按面积从大到小
    """
    H, W = bg01.shape

    # 1) 阈值
    if BG_THR_MODE.lower() == "quantile":
        thr = float(np.quantile(bg01.reshape(-1), BG_Q))
    else:
        thr = float(BG_THR)

    mask = (bg01 >= thr).astype(np.uint8)  # 0/1

    # 2) 形态学（连通更稳）
    if MORPH_K and MORPH_K >= 3:
        k = int(MORPH_K)
        kernel = np.ones((k, k), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=int(MORPH_ITERS))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=max(1, int(MORPH_ITERS)))

    # 3) 连通域
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    # stats: [label, x, y, w, h, area]（第0个是背景）
    boxes = []
    for i in range(1, num):
        x, y, w, h, area = stats[i]
        if area < MIN_AREA:
            continue
        x1, y1, x2, y2 = int(x), int(y), int(x + w), int(y + h)
        boxes.append([x1, y1, x2, y2, int(area)])

    # 按面积排序，限制数量
    boxes.sort(key=lambda b: b[4], reverse=True)
    boxes = boxes[:int(MAX_BOXES)]

    # 去掉 area 字段
    boxes = [b[:4] for b in boxes]
    return boxes, thr


def save_outputs(pil_img, rel, pred_cls, cam_dict):
    img_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    cam_mix01 = cam_u8_to01(cam_dict["mix"][0])
    cam_obj01 = cam_u8_to01(cam_dict["obj"][0])
    cam_bg01  = cam_u8_to01(cam_dict["bg"][0])

    out_mix = overlay_cam(img_bgr, cam_mix01, alpha=0.35)
    out_obj = overlay_cam(img_bgr, cam_obj01, alpha=0.35)
    out_bg  = overlay_cam(img_bgr, cam_bg01,  alpha=0.35)

    # --- 背景阈值 -> 框 ---
    boxes, thr = bg_threshold_to_boxes(cam_bg01)

    # 在你选的那张图上画框
    if DRAW_BOX_ON == "mix":
        out_loc = out_mix.copy()
    elif DRAW_BOX_ON == "obj":
        out_loc = out_obj.copy()
    else:
        out_loc = out_bg.copy()

    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(out_loc, (x1, y1), (x2, y2), (0, 0, 255), 2)

    # 组织输出路径（保持层级）
    save_subdir = os.path.join(OUTPUT_DIR, os.path.dirname(rel))
    ensure_dir(save_subdir)
    base = os.path.splitext(os.path.basename(rel))[0]

    cv2.imwrite(os.path.join(save_subdir, base + "_mix.png"), out_mix)
    cv2.imwrite(os.path.join(save_subdir, base + "_obj.png"), out_obj)
    cv2.imwrite(os.path.join(save_subdir, base + "_bg.png"),  out_bg)
    cv2.imwrite(os.path.join(save_subdir, base + "_bgthr_loc.png"), out_loc)

    # 保存灰度 cam（调参用）
    cv2.imwrite(os.path.join(save_subdir, base + "_mix_gray.png"), cam_dict["mix"][0])
    cv2.imwrite(os.path.join(save_subdir, base + "_obj_gray.png"), cam_dict["obj"][0])
    cv2.imwrite(os.path.join(save_subdir, base + "_bg_gray.png"),  cam_dict["bg"][0])

    return boxes, thr


def main():
    ensure_dir(OUTPUT_DIR)
    model = load_model(CKPT_PATH)

    for i, (img_path, rel) in enumerate(iter_images(INPUT_DIR), 1):
        pil_img = Image.open(img_path).convert("RGB")
        pred_cls, cam_dict = infer_cam_dict(model, pil_img)

        boxes, thr = save_outputs(pil_img, rel, pred_cls, cam_dict)

        print(f"[{i}] {rel}  pred_cls={pred_cls}  bg_thr={thr:.3f}  boxes={len(boxes)}")

    print(f"\nDone. Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()


