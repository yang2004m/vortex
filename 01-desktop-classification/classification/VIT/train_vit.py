# vit_binary_train.py
# Pure ViT binary classification training with timm + ImageFolder
# Dataset format:
#   data_root/
#     train/0/*.jpg  train/1/*.jpg
#     val/0/*.jpg    val/1/*.jpg

import os
import time
import random
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from torchvision import transforms

import timm
from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD

from models import deit_tscam_base_patch16_224
from models import deit_p2_base_patch16_224

@dataclass
class CFG:
    # ====== paths ======
    data_root: str = r"D:\Study\classification\data\Aurora-tscam"   # <<< 改这里
    out_dir: str = r"D:\Study\classification\VIT\result\p2_440_22"        # <<< 改这里

    # ====== model ======
    model_name: str = "deit_p2_base_patch16_224"  # 也可：vit_small_patch16_224, deit_small_patch16_224 等
    img_size: int = 224
    num_classes: int = 2

    # ====== train ======
    seed: int = 26
    epochs: int = 100
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 0.05
    num_workers: int = 0        # Windows 先用 0，稳定后改 2/4
    pin_memory: bool = False    # Windows 建议 False
    amp: bool = True

    # ====== aug ======
    color_jitter: float = 0.2
    random_erasing: float = 0.0


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(cfg: CFG):
    train_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(cfg.color_jitter, cfg.color_jitter, cfg.color_jitter, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD),
    ])
    return train_tf, val_tf


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    ce = nn.CrossEntropyLoss()

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        logits, *_ = model(x)
        loss = ce(logits, y)

        pred = logits.argmax(dim=1)
        correct += (pred == y).sum().item()
        total += y.numel()
        loss_sum += loss.item() * y.size(0)

    return loss_sum / max(total, 1), correct / max(total, 1)


def train_one_epoch(model, loader, optimizer, scaler, device, cfg: CFG):
    model.train()
    ce = nn.CrossEntropyLoss()

    loss_sum = 0.0
    correct = 0
    total = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if cfg.amp:
            with torch.cuda.amp.autocast():
                logits = model(x)
                loss = ce(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, *_ = model(x)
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

    # 打印类别分布（快速排查是否严重不均衡）
    def cls_count(ds):
        ys = [y for _, y in ds.samples]
        return np.bincount(ys, minlength=len(ds.classes))

    print("[INFO] classes:", train_ds.classes)
    print("[INFO] train counts:", cls_count(train_ds))
    print("[INFO] val   counts:", cls_count(val_ds))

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

    # --- model ---  vit模型
    # model = timm.create_model(cfg.model_name, pretrained=False, num_classes=cfg.num_classes)
    # model.to(device)

    #  p2 模型
    model = deit_p2_base_patch16_224(pretrained=False, num_classes=cfg.num_classes)  # 用你导入的模型类名
    model.to(device)

    # --- optim & sched ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    # 简单 cosine（按 epoch）
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    scaler = torch.cuda.amp.GradScaler(enabled=cfg.amp)

    best_acc = -1.0
    best_path = os.path.join(cfg.out_dir, "model_best.pth")

    for epoch in range(cfg.epochs):
        t0 = time.time()

        tr_loss, tr_acc = train_one_epoch(model, train_loader, optimizer, scaler, device, cfg)
        va_loss, va_acc = evaluate(model, val_loader, device)

        scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        dt = time.time() - t0
        print(f"Epoch {epoch+1:03d}/{cfg.epochs} | "
              f"lr={lr_now:.2e} | "
              f"train: loss={tr_loss:.4f} acc={tr_acc*100:.2f}% | "
              f"val: loss={va_loss:.4f} acc={va_acc*100:.2f}% | "
              f"time={dt:.1f}s")

        # save best
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_acc": best_acc,
                    "cfg": cfg.__dict__,
                    "classes": train_ds.classes,
                },
                best_path,
            )
            print(f"[SAVE] best -> {best_path}  best_acc={best_acc*100:.2f}%")

    print("[DONE] best_acc:", best_acc)


if __name__ == "__main__":
    main()
