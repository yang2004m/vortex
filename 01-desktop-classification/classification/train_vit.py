# train_vit.py
# 纯 ViT 二分类训练脚本（Aurora 二分类）

import os
import random
import time
import math

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm   # pip install timm


# ==============================
# 配置区
# ==============================
DATA_ROOT   = r"D:\Study\classification\data\Aurora-tscam"
MODEL_NAME  = "vit_base_patch16_224"
NUM_CLASSES = 2

BATCH_SIZE    = 16          # 如果还是内存不够就改成 8
NUM_EPOCHS    = 80
LR            = 3e-5
WEIGHT_DECAY  = 0.05

NUM_WORKERS   = 0           # ★ 关键：Windows 上先关掉多进程 DataLoader
SEED          = 42
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

SAVE_PATH     = r"D:\Study\classification\result\aurora_vit\1216_1600\vit_binary_best_v2.pth"
RESUME_PATH   = SAVE_PATH   # 想断点续训就指向上一次的 best 模型；不想就设成 "" 空串

WARMUP_EPOCHS = 5


# ==============================
# 小工具
# ==============================
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def accuracy(output, target):
    with torch.no_grad():
        pred = output.argmax(dim=1)
        correct = (pred == target).float().sum()
        return correct / target.size(0)


# ==============================
# 数据加载
# ==============================
def build_dataloaders(data_root):
    mean = [0.485, 0.456, 0.406]
    std  = [0.229, 0.224, 0.225]

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(
            brightness=0.2, contrast=0.2,
            saturation=0.2, hue=0.05
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    val_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_dir = os.path.join(data_root, "train")
    val_dir   = os.path.join(data_root, "val")

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds   = datasets.ImageFolder(val_dir, transform=val_tf)

    print("Class to index mapping:", train_ds.class_to_idx)
    print(f"Train size: {len(train_ds)}, Val size: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,     # ★ 这里使用 0
        pin_memory=False,            # Windows + num_workers=0，可以关掉
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=False,
    )

    return train_loader, val_loader


# ==============================
# ViT 模型
# ==============================
def build_model():
    model = timm.create_model(
        MODEL_NAME,
        pretrained=False,          # 用 ImageNet 预训练
        num_classes=NUM_CLASSES
    )
    model.to(DEVICE)

    if torch.cuda.device_count() > 1:
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
        model = nn.DataParallel(model)

    return model


# ==============================
# 训练 & 验证
# ==============================
def train_one_epoch(model, loader, criterion, optimizer, epoch):
    model.train()
    running_loss = 0.0
    running_acc  = 0.0
    n_samples    = 0

    t0 = time.time()
    for i, (images, labels) in enumerate(loader):
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        outputs = model(images)
        loss = criterion(outputs, labels)
        acc  = accuracy(outputs, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = labels.size(0)
        running_loss += loss.item() * bs
        running_acc  += acc.item() * bs
        n_samples    += bs

        if (i + 1) % 10 == 0:
            print(f"Epoch [{epoch}] Step [{i+1}/{len(loader)}] "
                  f"Loss: {loss.item():.4f}  Acc: {acc.item()*100:.2f}%")

    epoch_loss = running_loss / n_samples
    epoch_acc  = running_acc / n_samples
    print(f"==> Train Epoch [{epoch}] "
          f"Loss: {epoch_loss:.4f}  Acc: {epoch_acc*100:.2f}%  "
          f"time: {time.time()-t0:.1f}s")
    return epoch_loss, epoch_acc


def validate(model, loader, criterion, epoch):
    model.eval()
    running_loss = 0.0
    running_acc  = 0.0
    n_samples    = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)
            acc  = accuracy(outputs, labels)

            bs = labels.size(0)
            running_loss += loss.item() * bs
            running_acc  += acc.item() * bs
            n_samples    += bs

    epoch_loss = running_loss / n_samples
    epoch_acc  = running_acc / n_samples
    print(f"==> Val   Epoch [{epoch}] "
          f"Loss: {epoch_loss:.4f}  Acc: {epoch_acc*100:.2f}%")
    return epoch_loss, epoch_acc


# ==============================
# main
# ==============================
def main():
    print("Using device:", DEVICE)
    set_seed(SEED)

    train_loader, val_loader = build_dataloaders(DATA_ROOT)
    model = build_model()

    criterion = nn.CrossEntropyLoss().to(DEVICE)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=WEIGHT_DECAY
    )

    # warmup + cosine scheduler
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return float(epoch + 1) / float(WARMUP_EPOCHS)
        progress = (epoch - WARMUP_EPOCHS) / max(1, (NUM_EPOCHS - WARMUP_EPOCHS))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    best_acc = 0.0
    start_epoch = 1

    # ===== 断点续训 =====
    if RESUME_PATH and os.path.isfile(RESUME_PATH):
        print(f"==> Resume from {RESUME_PATH}")
        ckpt = torch.load(RESUME_PATH, map_location=DEVICE)
        model.load_state_dict(ckpt["model_state"])
        best_acc = ckpt.get("best_acc", 0.0)
        last_epoch = ckpt.get("epoch", 0)
        start_epoch = last_epoch + 1
        print(f"    start_epoch = {start_epoch}, best_acc = {best_acc*100:.2f}%")
        # 把 scheduler 同步到当前 epoch
        for e in range(last_epoch):
            scheduler.step()

    for epoch in range(start_epoch, NUM_EPOCHS + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n==== Epoch {epoch}/{NUM_EPOCHS}, lr = {current_lr:.6f} ====")

        train_one_epoch(model, train_loader, criterion, optimizer, epoch)
        val_loss, val_acc = validate(model, val_loader, criterion, epoch)

        scheduler.step()

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "best_acc": best_acc,
            }, SAVE_PATH)
            print(f"*** New best acc: {best_acc*100:.2f}%  Saved to {SAVE_PATH}")

    print(f"Training finished. Best val acc: {best_acc*100:.2f}%")

if __name__ == "__main__":
    main()
