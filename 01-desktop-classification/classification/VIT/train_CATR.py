# train_CATR_stable.py
# Aurora binary classification (0/1) with CATR model, grayscale 1-ch
# Dataset:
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
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.datasets import ImageFolder
from torchvision import transforms

from models import aurora_catr_440_p22  # 你的工厂函数


@dataclass
class CFG:
    data_root: str = r"D:\Study\classification\data\Aurora-tscam调整后"
    out_dir: str = r"D:\Study\classification\VIT\result\CATR\有预训练"

    img_size: int = 440
    num_classes: int = 2

    seed: int = 26
    epochs: int = 100
    batch_size: int = 8
    lr: float = 1e-4
    weight_decay: float = 0.05
    num_workers: int = 0
    pin_memory: bool = False
    amp: bool = True

    # aug
    brightness: float = 0.2
    contrast: float = 0.2

    # 关键：是否启用平衡采样（强烈建议 True）
    use_balanced_sampler: bool = True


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
        # 灰度图不要用 saturation/hue，容易无效或行为怪；只用亮度/对比度更稳
        transforms.ColorJitter(brightness=cfg.brightness, contrast=cfg.contrast),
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
    # w_c = total / (num_classes * count_c)
    counts = train_counts.astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = counts.sum() / (len(counts) * counts)
    return torch.tensor(w, dtype=torch.float32, device=device)


def build_balanced_sampler(ds: ImageFolder):
    # 每个样本权重 = 1 / class_count[y]
    ys = np.array([y for _, y in ds.samples], dtype=np.int64)
    class_counts = np.bincount(ys, minlength=len(ds.classes)).astype(np.float32)
    class_counts = np.maximum(class_counts, 1.0)
    w_per_class = 1.0 / class_counts
    w_per_sample = w_per_class[ys]
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(w_per_sample, dtype=torch.double),
        num_samples=len(ds),  # 每个 epoch 仍然看完“等量采样”的 len(ds) 次
        replacement=True
    )
    return sampler


@torch.no_grad()
def evaluate(model, loader, device, ce, num_classes=2):
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0

    pred_hist = np.zeros(num_classes, dtype=np.int64)
    tp = tn = fp = fn = 0  # 二分类统计（1为正类）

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

        pred_np = pred.detach().cpu().numpy().astype(np.int64).reshape(-1)
        pred_hist += np.bincount(pred_np, minlength=num_classes)

        if num_classes == 2:
            tp += ((pred == 1) & (y == 1)).sum().item()
            tn += ((pred == 0) & (y == 0)).sum().item()
            fp += ((pred == 1) & (y == 0)).sum().item()
            fn += ((pred == 0) & (y == 1)).sum().item()

    if pred_hist.sum() > 0:
        print("[VAL] pred_hist:", pred_hist, "ratio:", (pred_hist / pred_hist.sum()))

    if num_classes == 2:
        rec0 = tn / (tn + fp + 1e-9)
        rec1 = tp / (tp + fn + 1e-9)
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

                # 训练时 CATR 返回 (x_logits, attn_logits)
                if isinstance(out, (tuple, list)) and len(out) >= 2:
                    x_logits, attn_logits = out[0], out[1]

                    # ✅ 先保证能学：默认用“主分类 CE”
                    # 如果你确定 get_loss 正确，再换回 get_loss
                    loss, _, _ = model.get_loss(x_logits, attn_logits, y)

                    logits_for_acc = x_logits
                else:
                    logits_for_acc = out
                    loss = ce(logits_for_acc, y)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(x)
            if isinstance(out, (tuple, list)) and len(out) >= 2:
                x_logits = out[0]
                loss = ce(x_logits, y)
                logits_for_acc = x_logits
            else:
                logits_for_acc = out
                loss = ce(logits_for_acc, y)

            loss.backward()
            optimizer.step()

        pred = logits_for_acc.argmax(dim=1)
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
    print("[INFO] class_to_idx:", train_ds.class_to_idx)  # ✅ 确认 0/1 映射是否正确
    print("[INFO] train counts:", train_counts)
    print("[INFO] val   counts:", val_counts)

    # ✅ sampler：平衡每个batch的类别
    if cfg.use_balanced_sampler:
        sampler = build_balanced_sampler(train_ds)
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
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

    # model
    model = aurora_catr_440_p22(pretrained=True).to(device)

    # class-weight CE（保留你原来的策略）
    class_w = build_class_weight(train_counts, device)
    print("[INFO] class_weight:", class_w.detach().cpu().numpy().round(4).tolist())
    ce = nn.CrossEntropyLoss(weight=class_w)

    # 如果后面你要启用 model.get_loss()，确保它内部 CE 也一致
    if hasattr(model, "loss_ce"):
        model.loss_ce = nn.CrossEntropyLoss(weight=class_w)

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

        lr_now = optimizer.param_groups[0]["lr"]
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
