# train_cifar10.py
import os
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from tqdm import tqdm

# 你的 CAM 版 ResNet
from models.ResNetCAM import ResNetCAM


# ==========================
#         配置区
# ==========================
# cifar10 目录结构：
# cifar10/
#   train/airplane/...
#   train/automobile/...
#   ...
#   test/airplane/...
DATA_ROOT = r"D:\Study\classification\data\Aurora"
TRAIN_DIR = os.path.join(DATA_ROOT, "train")
VAL_DIR = os.path.join(DATA_ROOT, "val")

# 选择模型："resnet" 或 "resnet_cam"
MODEL_TYPE = "resnet_cam"          # 你想训练哪个就改成哪个

BATCH_SIZE = 128
EPOCHS = 20
LEARNING_RATE = 1e-4

# 权重 & 日志保存目录
SAVE_DIR = r"D:\Study\classification\result\aurora_resnet_cam"
os.makedirs(SAVE_DIR, exist_ok=True)

# 名字里带上模型类型和时间戳，方便区分
time_str = datetime.now().strftime("%Y%m%d_%H%M%S")
MODEL_PREFIX = f"{MODEL_TYPE}_resnet18_aurora_{time_str}"

LOG_FILE = os.path.join(SAVE_DIR, f"{MODEL_PREFIX}_train.log")


# ==========================
#        工具函数
# ==========================

def log_print(msg: str):
    """同时打印到屏幕 & 写到日志文件"""
    print(msg)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def build_dataloaders():
    """
    用 ImageFolder 读 cifar10/train & cifar10/test
    自动算 num_classes 和 class_to_idx
    """
    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomCrop(224, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(root=TRAIN_DIR, transform=train_tf)
    val_dataset = datasets.ImageFolder(root=VAL_DIR, transform=val_tf)

    num_classes = len(train_dataset.classes)
    log_print(f"检测到类别数：{num_classes}")
    log_print(f"类别列表：{train_dataset.classes}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    return train_loader, val_loader, num_classes


def build_model(num_classes: int, device: torch.device):
    """
    根据 MODEL_TYPE 构建模型
    """
    if MODEL_TYPE == "resnet":
        # 标准 ResNet18
        model = models.resnet18(pretrained=False)
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        log_print("使用 torchvision ResNet18")
    elif MODEL_TYPE == "resnet_cam":
        # 你的 CAM 版 ResNet18
        model = ResNetCAM(num_classes=num_classes, pretrained=False)
        log_print("使用 ResNetCAM")
    else:
        raise ValueError(f"未知 MODEL_TYPE: {MODEL_TYPE}")

    model = model.to(device)
    return model


# ==========================
#          主流程
# ==========================

def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log_print(f"使用设备：{device}")
    log_print(f"日志文件：{LOG_FILE}")

    train_loader, val_loader, num_classes = build_dataloaders()
    model = build_model(num_classes, device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_acc = 0.0
    best_val_epoch = 0

    for epoch in range(EPOCHS):
        # ========== Train ==========
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_bar = tqdm(train_loader, desc=f"Train {epoch + 1}/{EPOCHS}")
        for imgs, labels in train_bar:
            imgs = imgs.to(device)
            labels = labels.to(device)

            outputs = model(imgs)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (preds == labels).sum().item()

            train_bar.set_postfix({
                "loss": f"{train_loss / train_total:.4f}",
                "acc": f"{100 * train_correct / train_total:.2f}%"
            })
        train_bar.close()

        train_epoch_loss = train_loss / train_total
        train_epoch_acc = 100 * train_correct / train_total

        # ========== Val ==========
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            val_bar = tqdm(val_loader, desc=f"Val   {epoch + 1}/{EPOCHS}")
            for imgs, labels in val_bar:
                imgs = imgs.to(device)
                labels = labels.to(device)

                outputs = model(imgs)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * imgs.size(0)
                _, preds = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (preds == labels).sum().item()

                val_bar.set_postfix({
                    "loss": f"{val_loss / val_total:.4f}",
                    "acc": f"{100 * val_correct / val_total:.2f}%"
                })
            val_bar.close()

        val_epoch_loss = val_loss / val_total
        val_epoch_acc = 100 * val_correct / val_total

        # ====== 这一轮总结 ======
        log_print(
            f"\n===== Epoch {epoch + 1}/{EPOCHS} =====\n"
            f"Train Loss: {train_epoch_loss:.4f} | Train Acc: {train_epoch_acc:.2f}%\n"
            f"Val   Loss: {val_epoch_loss:.4f} | Val   Acc: {val_epoch_acc:.2f}%"
        )

        # ====== 保存最优模型 ======
        if val_epoch_acc > best_val_acc:
            best_val_acc = val_epoch_acc
            best_val_epoch = epoch + 1
            best_path = os.path.join(SAVE_DIR, f"{MODEL_PREFIX}_best.pth")
            torch.save(model.state_dict(), best_path)
            log_print(
                f"✅ 最优模型更新：Epoch {best_val_epoch} | Best Val Acc: {best_val_acc:.2f}%\n"
                f"   保存路径：{best_path}"
            )

    # 训练结束，存最后一轮
    last_path = os.path.join(SAVE_DIR, f"{MODEL_PREFIX}_last.pth")
    torch.save(model.state_dict(), last_path)

    log_print("\n==================== Training Finished ====================")
    log_print(f"Best Val Acc: {best_val_acc:.2f}% (Epoch {best_val_epoch})")
    log_print(f"Best model path: {os.path.join(SAVE_DIR, f'{MODEL_PREFIX}_best.pth')}")
    log_print(f"Last model path: {last_path}")


if __name__ == "__main__":
    main()
