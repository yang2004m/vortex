# -*- coding: utf-8 -*-
"""
用你自己的 network.py 里的 WSOLSystem 训练（Background-Aware CAM）
- 脚本结构尽量对齐“第一个文件夹”的 train.py：cfg->dataloader->model->train/val loop->ckpt/log
- 不使用 pytorch_lightning.Trainer
- 直接调用 network.py: WSOLSystem + cal_stagger_loss
"""

import os
import sys
import pprint
import datetime

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# =========================
# 0) 尝试复用你第一个文件夹的工具；若不存在就提供 fallback
# =========================
try:
    from lib.config.default import config as cfg
    from lib.core.functions import prepare_env
    from lib.utils import mkdir, Logger
except Exception:
    # fallback：保证脚本独立可跑
    class _Cfg: pass
    cfg = _Cfg()
    cfg.BASIC = _Cfg()
    cfg.DATA = _Cfg()
    cfg.MODEL = _Cfg()
    cfg.SOLVER = _Cfg()
    cfg.TRAIN = _Cfg()
    cfg.TEST = _Cfg()

    def prepare_env(_cfg): pass

    def mkdir(p):
        os.makedirs(p, exist_ok=True)

    class Logger(object):
        def __init__(self, filename):
            self.terminal = sys.stdout
            self.log = open(filename, "a", encoding="utf-8")
        def write(self, message):
            self.terminal.write(message)
            self.log.write(message)
        def flush(self):
            self.terminal.flush()
            self.log.flush()


# =========================
# 1) 直接导入你的 network.py
# =========================
# 你的 network.py 里必须有 WSOLSystem 类
from network import WSOLSystem


# =========================
# 2) 基础工具：AverageMeter / accuracy / lr schedule
# =========================
class AverageMeter:
    def __init__(self):
        self.reset()
    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0
    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * int(n)
        self.count += int(n)
        self.avg = self.sum / self.count if self.count > 0 else 0.0

def top1_acc_from_logits(logits, y):
    # logits: [B,K], y: [B]
    pred = torch.argmax(logits, dim=1)
    return (pred == y).float().mean().item() * 100.0

def adjust_lr(optimizer, epoch, cfg):
    lr = cfg.SOLVER.START_LR
    for step in cfg.SOLVER.LR_STEPS:
        if epoch >= step:
            lr *= cfg.SOLVER.LR_FACTOR
    for pg in optimizer.param_groups:
        pg["lr"] = lr


# =========================
# 3) CONFIG（按“第一个文件夹”的写法：写死在这里）
# =========================
def init_cfg_and_args():
    cfg.BASIC.ROOT_DIR = os.path.abspath(os.path.dirname(__file__))

    # ===== 数据路径：ImageFolder 格式 =====
    # 目录结构：
    # DATADIR/
    #   train/0/*.jpg   train/1/*.jpg
    #   val/0/*.jpg     val/1/*.jpg
    cfg.DATA.DATASET = "AuroraBinary"
    cfg.DATA.DATADIR = r"D:\Study\classification\data\Aurora-tscam"  # <<< 改这里
    cfg.DATA.NUM_CLASSES = 2

    # ===== 图像预处理 =====
    cfg.DATA.RESIZE_SIZE = 256
    cfg.DATA.CROP_SIZE = 224
    cfg.DATA.IMAGE_MEAN = [0.485, 0.456, 0.406]
    cfg.DATA.IMAGE_STD  = [0.229, 0.224, 0.225]

    # ===== 模型配置（对应 network.py）=====
    cfg.MODEL.BACKBONE = "resnet50"   # 你 network.py 用 torchvision resnet: resnet18/50/101...
    cfg.MODEL.MEA_M_DIM = 60          # mea_m_dim
    cfg.MODEL.ARCH = "backgroundcam_wsolsystem"

    # stagger loss 权重（与你 network.py 的默认一致即可）
    cfg.TRAIN.LMBDA1 = 1.0
    cfg.TRAIN.LMBDA2 = 0.3
    cfg.TRAIN.LMBDA3 = 0.3
    cfg.TRAIN.LMBDA4 = 0.2

    # ===== 训练超参 =====
    cfg.BASIC.SEED = 26
    cfg.TRAIN.BATCH_SIZE = 32
    cfg.TEST.BATCH_SIZE = 32
    cfg.BASIC.NUM_WORKERS = 4
    cfg.BASIC.DISP_FREQ = 10

    # LR schedule（你 network.py 的 configure_optimizers 是 milestones=[15,30,45]，这里也可对齐）
    cfg.SOLVER.START_LR = 1.7e-4      # 注意：network.py 里 __init__ 默认写成 1.7e1-4 有坑，务必从外部传正确值:contentReference[oaicite:1]{index=1}
    cfg.SOLVER.NUM_EPOCHS = 60
    cfg.SOLVER.LR_STEPS = [15, 30, 45]
    cfg.SOLVER.LR_FACTOR = 0.1
    cfg.SOLVER.WEIGHT_DECAY = 1e-4
    cfg.SOLVER.MUMENTUM = 0.9

    # ===== 保存路径 =====
    cfg.BASIC.TIME = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
    cfg.BASIC.SAVE_DIR = os.path.join(
        cfg.BASIC.ROOT_DIR,
        "ckpt_cls",
        cfg.DATA.DATASET,
        f"{cfg.MODEL.ARCH}_{cfg.MODEL.BACKBONE}_SEED{cfg.BASIC.SEED}_BS{cfg.TRAIN.BATCH_SIZE}_{cfg.BASIC.TIME}",
    )

    cfg.BASIC.BACKUP_CODES = False
    cfg.BASIC.BACKUP_LIST = ["lib"]


# =========================
# 4) Dataloaders（ImageFolder）
# =========================
def create_dataloaders(cfg):
    mean, std = cfg.DATA.IMAGE_MEAN, cfg.DATA.IMAGE_STD

    tf_train = transforms.Compose([
        transforms.Resize((cfg.DATA.RESIZE_SIZE, cfg.DATA.RESIZE_SIZE)),
        transforms.RandomResizedCrop(cfg.DATA.CROP_SIZE, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    tf_val = transforms.Compose([
        transforms.Resize((cfg.DATA.RESIZE_SIZE, cfg.DATA.RESIZE_SIZE)),
        transforms.CenterCrop(cfg.DATA.CROP_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_dir = os.path.join(cfg.DATA.DATADIR, "train")
    val_dir   = os.path.join(cfg.DATA.DATADIR, "val")

    train_set = datasets.ImageFolder(train_dir, transform=tf_train)
    val_set   = datasets.ImageFolder(val_dir, transform=tf_val)

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.BASIC.NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.TEST.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.BASIC.NUM_WORKERS,
        pin_memory=True,
        drop_last=False,
    )

    print(f"Train size: {len(train_set)}, Val size: {len(val_set)}")
    print(f"Classes: {train_set.classes}")
    return train_loader, val_loader


# =========================
# 5) Model & Optimizer（直接用 network.py 的 WSOLSystem）
# =========================
def create_model_and_optimizer(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = WSOLSystem(
        backbone=cfg.MODEL.BACKBONE,
        mea_m_dim=cfg.MODEL.MEA_M_DIM,
        class_num=cfg.DATA.NUM_CLASSES,
        lr=cfg.SOLVER.START_LR,
        num_workers=cfg.BASIC.NUM_WORKERS,
        max_epoch=cfg.SOLVER.NUM_EPOCHS,
        lmbda1=cfg.TRAIN.LMBDA1,
        lmbda2=cfg.TRAIN.LMBDA2,
        lmbda3=cfg.TRAIN.LMBDA3,
        lmbda4=cfg.TRAIN.LMBDA4,
    ).to(device)

    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model).to(device)

    # 这里直接复用 network.py 的优化器配置（更“公平复现”）
    # network.py: SGD(lr=self.hparams.lr, wd=1e-4, momentum=0.9) + MultiStepLR([15,30,45], gamma=0.1)
    if hasattr(model, "module"):
        optim_pack = model.module.configure_optimizers()
    else:
        optim_pack = model.configure_optimizers()

    optimizer = optim_pack["optimizer"]
    scheduler = optim_pack.get("lr_scheduler", None)

    return device, model, optimizer, scheduler


# =========================
# 6) Train / Val loop（核心：调用 cal_stagger_loss）
# =========================
def forward_and_loss(model, images, labels):
    """
    labels: [B] -> network.py 的 cal_stagger_loss 用 targets.squeeze(1)，所以这里变成 [B,1]
    """
    if hasattr(model, "module"):
        m = model.module
    else:
        m = model

    y = labels.view(-1, 1)  # [B,1] 适配 network.py 的 targets.squeeze(1):contentReference[oaicite:3]{index=3}

    feat = m.backbone(images)
    zo = m.mea_o(feat)
    zb = m.mea_b(feat)
    oo = m.cls_o(zo)
    bo = m.cls_b(zo)
    ob = m.cls_o(zb)
    bb = m.cls_b(zb)

    logs = m.cal_stagger_loss(oo, ob, bo, bb, targets=y)  # dict: loss,l_oo,l_bo,l_ob,l_bb
    loss = logs["loss"]
    # 训练/验证精度：用 oo 分支（object classifier）最合理
    acc1 = top1_acc_from_logits(oo, labels)
    return loss, logs, acc1


def train_one_epoch(train_loader, model, device, optimizer, epoch, cfg):
    model.train()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for it, (images, labels) in enumerate(train_loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        loss, logs, acc1 = forward_and_loss(model, images, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc1, images.size(0))

        if it % cfg.BASIC.DISP_FREQ == 0 or it == len(train_loader) - 1:
            lr = optimizer.param_groups[0]["lr"]
            print(f"Train E{epoch:03d} [{it+1:04d}/{len(train_loader):04d}] "
                  f"lr={lr:.6f} loss={loss_meter.val:.4f}({loss_meter.avg:.4f}) "
                  f"acc1={acc_meter.val:.2f}({acc_meter.avg:.2f})")

    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def validate_one_epoch(val_loader, model, device, epoch, cfg):
    model.eval()
    loss_meter = AverageMeter()
    acc_meter = AverageMeter()

    for it, (images, labels) in enumerate(val_loader):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        loss, logs, acc1 = forward_and_loss(model, images, labels)

        loss_meter.update(loss.item(), images.size(0))
        acc_meter.update(acc1, images.size(0))

    print(f"Val   E{epoch:03d} loss={loss_meter.avg:.4f} acc1={acc_meter.avg:.2f}")
    return loss_meter.avg, acc_meter.avg


# =========================
# 7) MAIN（对齐第一个脚本：log/ckpt + best）
# =========================
def main():
    init_cfg_and_args()

    mkdir(cfg.BASIC.SAVE_DIR)
    log_dir = os.path.join(cfg.BASIC.SAVE_DIR, "log")
    ckpt_dir = os.path.join(cfg.BASIC.SAVE_DIR, "ckpt")
    mkdir(log_dir)
    mkdir(ckpt_dir)

    log_file = os.path.join(cfg.BASIC.SAVE_DIR, f"Log_{cfg.BASIC.TIME}.txt")
    sys.stdout = Logger(log_file)

    prepare_env(cfg)
    print("====== Config ======")
    pprint.pprint(cfg.__dict__ if hasattr(cfg, "__dict__") else cfg)

    train_loader, val_loader = create_dataloaders(cfg)
    device, model, optimizer, scheduler = create_model_and_optimizer(cfg)

    best_acc = 0.0
    best_epoch = 0

    for epoch in range(1, cfg.SOLVER.NUM_EPOCHS + 1):
        # 如果你不想用 network.py 的 scheduler，也可用 adjust_lr(optimizer,...)
        # 这里优先使用 network.py 的 MultiStepLR（更一致）

        train_loss, train_acc = train_one_epoch(train_loader, model, device, optimizer, epoch, cfg)
        val_loss, val_acc = validate_one_epoch(val_loader, model, device, epoch, cfg)

        if scheduler is not None:
            # lightning 里是每 epoch step，这里也按 epoch step
            scheduler.step()

        # save last
        ckpt_path = os.path.join(ckpt_dir, f"model_epoch{epoch}.pth")
        torch.save({
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "best_acc": best_acc,
        }, ckpt_path)

        # save best
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = epoch
            best_path = os.path.join(ckpt_dir, "model_best.pth")
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "best_acc": best_acc,
            }, best_path)

        print(f"Epoch {epoch:03d} done. Best acc={best_acc:.2f} @ epoch {best_epoch:03d}")

    print(f"Training finished. Best acc={best_acc:.2f} @ epoch {best_epoch:03d}")


if __name__ == "__main__":
    main()
