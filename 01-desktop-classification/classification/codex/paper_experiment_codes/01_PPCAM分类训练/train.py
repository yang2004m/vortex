# =============================================================================
# 实验1：PPCAM 分类训练 —— 当前活动训练入口的独立可读整理副本
#
# 原始来源：D:\Study\classification\VIT\1225最新的train.py
# 原始 SHA256：346A9A729EAF749B8CCD7537024746162F487C74D14889FABAF53D56576EFE7B
#
# 原始注释和训练逻辑均保留。仅有两处整理性修改：
# 1) 从同目录 model.py 导入模型，避免隐藏关键模型代码；
# 2) out_dir 改到本 Codex 实验目录，避免写入原始 VIT/result。
# 本文件不会自行运行；只有直接执行本文件时才会开始训练。
# =============================================================================

# vit_binary_train.py
# Pure ViT binary classification training with ImageFolder (grayscale 1-ch)
# Dataset format:
#   data_root/
#     train/0/*.jpg  train/1/*.jpg
#     val/0/*.jpg    val/1/*.jpg

import os
import time
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms

from model import deit_p2_base_patch16_224


@dataclass
class CFG:
    # ====== paths ======
    data_root: str = r"D:\Study\classification\data\Aurora-tscam调整后"   # <<< 改这里
    # 原始 out_dir: r"D:\Study\classification\VIT\result\p2_440_22"
    out_dir: str = str(Path(__file__).resolve().parent / "outputs")

    # ====== model ======
    img_size: int = 440
    num_classes: int = 2

    # ====== train ======
    seed: int = 26
    epochs: int = 100
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.05
    num_workers: int = 0        # Windows 先用 0，稳定后改 2/4
    pin_memory: bool = False    # Windows 建议 False
    amp: bool = True

    # ====== aug ======
    color_jitter: float = 0.2


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(cfg: CFG):
    train_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.Grayscale(num_output_channels=1),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(cfg.color_jitter, cfg.color_jitter, cfg.color_jitter, 0.05),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])
    return train_tf, val_tf


def cls_count(ds: ImageFolder):
    ys = [y for _, y in ds.samples]
    return np.bincount(ys, minlength=len(ds.classes))


def build_class_weight(train_counts: np.ndarray, device):
    """
    逆频率权重（均值约为1），缓解“全预测成多数类”的塌陷
    w_c = total / (num_classes * count_c)
    """
    counts = train_counts.astype(np.float32)
    counts = np.maximum(counts, 1.0)  # 防止除0
    w = counts.sum() / (len(counts) * counts)
    w_t = torch.tensor(w, dtype=torch.float32, device=device)
    return w_t


@torch.no_grad()
def evaluate(model, loader, device, ce, num_classes=2):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0

    pred_hist = np.zeros(num_classes, dtype=np.int64)

    # confusion
    tp = tn = fp = fn = 0  # 对二分类有用（假设 1 是正类）

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        out = model(x)
        logits = out[0] if isinstance(out, (tuple, list)) else out
        loss = ce(logits, y)

        pred = logits.argmax(dim=1)

        correct += (pred == y).sum().item()
        total += y.numel()
        loss_sum += loss.item() * y.size(0)

        # pred hist
        pred_np = pred.detach().cpu().numpy().astype(np.int64).reshape(-1)
        pred_hist += np.bincount(pred_np, minlength=num_classes)

        # 二分类召回统计
        if num_classes == 2:
            tp += ((pred == 1) & (y == 1)).sum().item()
            tn += ((pred == 0) & (y == 0)).sum().item()
            fp += ((pred == 1) & (y == 0)).sum().item()
            fn += ((pred == 0) & (y == 1)).sum().item()

    if pred_hist.sum() > 0:
        print("[VAL] pred_hist:", pred_hist, "ratio:", (pred_hist / pred_hist.sum()))

    if num_classes == 2:
        rec0 = tn / (tn + fp + 1e-9)  # 0类召回
        rec1 = tp / (tp + fn + 1e-9)  # 1类召回
        print(f"[VAL] rec0={rec0*100:.2f}% rec1={rec1*100:.2f}%  (tp={tp},tn={tn},fp={fp},fn={fn})")

    return loss_sum / max(total, 1), correct / max(total, 1)


def train_one_epoch(model, loader, optimizer, scaler, device, cfg: CFG, ce):
    model.train()

    loss_sum = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if cfg.amp:
            with torch.cuda.amp.autocast():
                out = model(x)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                loss = ce(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(x)
            logits = out[0] if isinstance(out, (tuple, list)) else out
            loss = ce(logits, y)
            loss.backward()
            optimizer.step()

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
        loss_sum += loss.item() * y.size(0)

    return loss_sum / max(total, 1), correct / max(total, 1)


def main():
    cfg = CFG()
    os.makedirs(cfg.out_dir, exist_ok=True)

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] device:", device)

    train_tf, val_tf = build_transforms(cfg)

    train_dir = os.path.join(cfg.data_root, "train")
    val_dir = os.path.join(cfg.data_root, "val")
    assert os.path.isdir(train_dir), f"missing: {train_dir}"
    assert os.path.isdir(val_dir), f"missing: {val_dir}"

    train_ds = ImageFolder(train_dir, transform=train_tf)
    val_ds = ImageFolder(val_dir, transform=val_tf)

    train_counts = cls_count(train_ds)
    val_counts = cls_count(val_ds)
    print("[INFO] classes:", train_ds.classes)
    print("[INFO] train counts:", train_counts)
    print("[INFO] val   counts:", val_counts)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    # --- model ---
    model = deit_p2_base_patch16_224(pretrained=False, num_classes=cfg.num_classes)
    model.to(device)

    # --- class-weight CE (关键修复点) ---
    class_w = build_class_weight(train_counts, device)
    print("[INFO] class_weight:", class_w.detach().cpu().numpy().round(4).tolist())
    ce = nn.CrossEntropyLoss(weight=class_w)

    # --- optim & sched ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    best_acc = -1.0
    best_path = os.path.join(cfg.out_dir, "model_best.pth")

    for epoch in range(cfg.epochs):
        t0 = time.time()

        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, scaler, device, cfg, ce)
        va_loss, va_acc = evaluate(model, val_loader, device, ce, num_classes=cfg.num_classes)

        scheduler.step()

        lr_now = optimizer.param_groups[0]['lr']
        dt = time.time() - t0
        print(f"Epoch {epoch+1:03d}/{cfg.epochs} | "
              f"lr={lr_now:.2e} | "
              f"train: loss={tr_loss:.4f} acc={tr_acc*100:.2f}% | "
              f"val: loss={va_loss:.4f} acc={va_acc*100:.2f}% | "
              f"time={dt:.1f}s")

        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_acc": best_acc,
                    "cfg": cfg.__dict__,
                    "classes": train_ds.classes,
                    "class_weight": class_w.detach().cpu().numpy().tolist(),
                },
                best_path,
            )
            print(f"[SAVE] best -> {best_path}  best_acc={best_acc*100:.2f}%")

    print("[DONE] best_acc:", best_acc)


if __name__ == "__main__":
    main()
