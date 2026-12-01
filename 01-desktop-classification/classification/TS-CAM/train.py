# -*- coding: utf-8 -*-
"""
纯分类训练脚本：ViT(DeiT) + TS-CAM 结构，只做分类训练/验证，不做定位。
- 不读取 yaml / config_file
- 不用 argparse，所有参数在代码里设置
- 仍然使用 lib/config/default.py 里的 config (cfg) 结构，方便以后直接接上 TS-CAM 的定位代码。
"""

import os
import sys
import pprint
import datetime

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ====== 项目里的模块 ======
from lib.config.default import config as cfg          # 就是 config.default 里的 __C
from lib.core.functions import prepare_env
from lib.utils import mkdir, Logger

from timm.models import create_model as create_deit_model
from timm.optim import create_optimizer


# ----------------------------------------------------------------------
# 1. 工具：AverageMeter / accuracy / adjust_lr
# ----------------------------------------------------------------------

class AverageMeter(object):
    """计算并存储当前值和平均值"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0      # 当前值
        self.avg = 0.0      # 平均值
        self.sum = 0.0      # 累积和
        self.count = 0      # 累积样本数

    def update(self, val, n=1):
        self.val = float(val)
        self.sum += float(val) * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0


def accuracy(output, target, topk=(1,)):
    """计算 top-k 分类精度，返回 list，每个元素是一个 tensor（百分比）"""
    maxk = max(topk)
    batch_size = target.size(0)

    # output: [B, num_classes]
    _, pred = output.topk(maxk, 1, True, True)  # [B, maxk]
    pred = pred.t()                             # [maxk, B]
    correct = pred.eq(target.view(1, -1).expand_as(pred))  # [maxk, B]

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def adjust_learning_rate_normal(optimizer, epoch, cfg):
    """
    简单的 step LR 调度：
    lr = START_LR * (LR_FACTOR ^ #steps)
    where step in LR_STEPS and epoch >= step
    """
    lr = cfg.SOLVER.START_LR
    for step in cfg.SOLVER.LR_STEPS:
        if epoch >= step:
            lr *= cfg.SOLVER.LR_FACTOR

    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


# ----------------------------------------------------------------------
# 2. DummyWriter：占位，避免 tensorboard 依赖
# ----------------------------------------------------------------------

class DummyWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def close(self):
        pass


# ==============================
#         CONFIG 区域
# ==============================
def init_cfg_and_args():
    """
    在这里直接写死你要用的配置和优化器参数。
    返回:
        args   : 一个简单的对象，给 create_optimizer 用
    """
    # ---- 基本路径与数据集 ----
    # 项目根目录：TS-CAM 这一层
    cfg.BASIC.ROOT_DIR = os.path.abspath(os.path.dirname(__file__))

    # 数据根目录（下面有 train / val /0 /1）
    cfg.DATA.DATASET = 'AuroraBinary'
    cfg.DATA.DATADIR = r"D:\Study\classification\data\Aurora-tscam调整后"  # <--- 改成你的路径

    # 类别数
    cfg.DATA.NUM_CLASSES = 2

    # 图像尺寸
    cfg.DATA.RESIZE_SIZE = 440
    cfg.DATA.CROP_SIZE = 224
    cfg.DATA.IMAGE_MEAN = [0.485, 0.456, 0.406]
    cfg.DATA.IMAGE_STD = [0.229, 0.224, 0.225]

    # 模型（要和 lib/models/deit.py 里注册的名字一致）
    cfg.MODEL.ARCH = 'deit_tscam_base_patch16_224'
    cfg.BASIC.SEED = 26

    # 训练相关
    cfg.TRAIN.BATCH_SIZE = 32
    cfg.TEST.BATCH_SIZE = 32
    cfg.BASIC.NUM_WORKERS = 4
    cfg.BASIC.DISP_FREQ = 10

    # solver 学习率等
    cfg.SOLVER.START_LR = 1e-5
    cfg.SOLVER.NUM_EPOCHS = 60       # 训练多少 epoch
    cfg.SOLVER.LR_STEPS = [30, 45]    # 在这些 epoch 后 lr *= LR_FACTOR
    cfg.SOLVER.LR_FACTOR = 0.1
    cfg.SOLVER.WEIGHT_DECAY = 0.05
    cfg.SOLVER.MUMENTUM = 0.9

    # 保存路径
    cfg.BASIC.TIME = datetime.datetime.now().strftime('%Y-%m-%d-%H-%M')
    cfg.BASIC.SAVE_DIR = os.path.join(
        cfg.BASIC.ROOT_DIR,
        'ckpt_cls',
        cfg.DATA.DATASET,
        '{}_CLS_SEED{}_BS{}_{}'.format(
            cfg.MODEL.ARCH, cfg.BASIC.SEED, cfg.TRAIN.BATCH_SIZE, cfg.BASIC.TIME
        )
    )

    # 关闭备份代码逻辑，避免找不到 tools 之类的目录
    cfg.BASIC.BACKUP_CODES = False
    cfg.BASIC.BACKUP_LIST = ['lib']

    # ---- 给 create_optimizer 准备一个“假 args” ----
    class Args:
        pass

    args = Args()
    # 模型结构相关
    args.model = cfg.MODEL.ARCH
    args.drop = 0.0
    args.drop_path = 0.1

    # 优化器相关（对照 update_config 里的默认值）
    args.opt = 'adamw'
    args.lr = cfg.SOLVER.START_LR
    args.weight_decay = cfg.SOLVER.WEIGHT_DECAY
    args.momentum = cfg.SOLVER.MUMENTUM
    args.opt_eps = 1e-8
    args.opt_betas = None
    args.clip_grad = None

    # 这些 create_optimizer 基本不用到，但写上无害
    args.model_ema = False
    args.model_ema_decay = 0.99996
    args.model_ema_force_cpu = False

    return args


# ==============================
#       数据加载部分
# ==============================
def create_dataloaders(cfg):
    """
    用 torchvision.datasets.ImageFolder 读
    DATA.DATADIR/train 和 DATA.DATADIR/val 下的 0 / 1 文件夹
    """
    mean = cfg.DATA.IMAGE_MEAN
    std = cfg.DATA.IMAGE_STD

    transform_train = transforms.Compose([
        transforms.Resize((cfg.DATA.RESIZE_SIZE, cfg.DATA.RESIZE_SIZE)),
        transforms.RandomResizedCrop(cfg.DATA.CROP_SIZE, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    transform_val = transforms.Compose([
        transforms.Resize((cfg.DATA.RESIZE_SIZE, cfg.DATA.RESIZE_SIZE)),
        transforms.CenterCrop(cfg.DATA.CROP_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    train_dir = os.path.join(cfg.DATA.DATADIR, 'train')
    val_dir = os.path.join(cfg.DATA.DATADIR, 'val')

    train_set = datasets.ImageFolder(train_dir, transform=transform_train)
    val_set = datasets.ImageFolder(val_dir, transform=transform_val)

    train_loader = DataLoader(
        train_set,
        batch_size=cfg.TRAIN.BATCH_SIZE,
        shuffle=True,
        num_workers=cfg.BASIC.NUM_WORKERS,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=cfg.TEST.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.BASIC.NUM_WORKERS,
        pin_memory=True,
    )

    print(f"Train size: {len(train_set)}, Val size: {len(val_set)}")
    print(f"Classes: {train_set.classes}")

    return train_loader, val_loader


# ==============================
#       模型 & 优化器
# ==============================
def create_model_and_optimizer(cfg, args):
    print('==> Preparing DeiT-TS-CAM model for classification...')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        print("WARNING: CUDA is not available, using CPU.")

    # 创建 TS-CAM 的 ViT 模型
    model = create_deit_model(
        args.model,
        pretrained=False,
        num_classes=cfg.DATA.NUM_CLASSES,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
        drop_block_rate=None,
    )

    # 多卡
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model).to(device)
    else:
        model = model.to(device)

    optimizer = create_optimizer(args, model)
    criterion = nn.CrossEntropyLoss().to(device)

    print('Model & optimizer ready.')
    return device, model, optimizer, criterion


# ==============================
#        训练 & 验证
# ==============================
def train_one_epoch(train_loader, model, device, criterion, optimizer,
                    epoch, writer, cfg, global_step):
    losses = AverageMeter()
    top1 = AverageMeter()

    model.train()

    for i, (images, targets) in enumerate(train_loader):
        global_step += 1

        images = images.to(device)
        targets = targets.to(device)

        # TS-CAM 模型在 train 模式下一般返回的是 logits（Tensor）
        out = model(images, return_cam=False)
        if isinstance(out, tuple):
            outputs, _ = out   # 兼容一下万一返回 (logits, cams)
        else:
            outputs = out

        loss = criterion(outputs, targets)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 统计
        losses.update(loss.item(), images.size(0))
        prec1, = accuracy(outputs.data, targets, topk=(1,))
        top1.update(prec1.item(), images.size(0))

        # 写日志（DummyWriter 里是空实现，不会真的写）
        writer.add_scalar('train/loss_iter', loss.item(), global_step)
        writer.add_scalar('train/acc1_iter', prec1.item(), global_step)

        if i % cfg.BASIC.DISP_FREQ == 0 or i == len(train_loader) - 1:
            print(('Train Epoch: [{0}][{1}/{2}], lr: {lr:.6f}\t'
                   'Loss {loss.val:.4f} ({loss.avg:.4f})\t'
                   'Prec@1 {top1.val:.3f} ({top1.avg:.3f})'.format(
                       epoch, i + 1, len(train_loader), loss=losses,
                       top1=top1, lr=optimizer.param_groups[-1]['lr'])))

    return global_step, losses.avg, top1.avg


def validate_one_epoch(val_loader, model, device, criterion,
                       epoch, writer, cfg, global_step):
    losses = AverageMeter()
    top1 = AverageMeter()

    model.eval()
    with torch.no_grad():
        for i, (images, targets) in enumerate(val_loader):
            global_step += 1

            images = images.to(device)
            targets = targets.to(device)

            # eval 模式下，TSCAM forward 返回 (logits, cams)
            out = model(images, return_cam=True)
            if isinstance(out, tuple):
                outputs, cams = out   # cams 先保留着，后面做定位会用到
            else:
                outputs = out
                cams = None

            loss = criterion(outputs, targets)

            losses.update(loss.item(), images.size(0))
            prec1, = accuracy(outputs.data, targets, topk=(1,))
            top1.update(prec1.item(), images.size(0))

            writer.add_scalar('val/loss_iter', loss.item(), global_step)
            writer.add_scalar('val/acc1_iter', prec1.item(), global_step)

        print('Val Epoch: [{}]\tLoss {:.4f}\tAcc@1 {:.3f}'.format(
            epoch, losses.avg, top1.avg))

    return global_step, losses.avg, top1.avg



# ==============================
#               MAIN
# ==============================
def main():
    # 1. 设置 cfg & 假 args
    args = init_cfg_and_args()

    # 2. 创建日志 & ckpt 目录
    log_dir = os.path.join(cfg.BASIC.SAVE_DIR, 'log')
    ckpt_dir = os.path.join(cfg.BASIC.SAVE_DIR, 'ckpt')
    mkdir(log_dir)
    mkdir(ckpt_dir)
    log_file = os.path.join(cfg.BASIC.SAVE_DIR, 'Log_' + cfg.BASIC.TIME + '.txt')

    # 3. 环境准备（随机种子等；BACKUP_CODES 已经关掉）
    prepare_env(cfg)

    # 4. 日志重定向 + DummyWriter
    sys.stdout = Logger(log_file)
    print("====== Config ======")
    pprint.pprint(cfg)
    writer = DummyWriter()

    # 5. 数据加载
    train_loader, val_loader = create_dataloaders(cfg)

    # 6. 模型 & 优化器
    device, model, optimizer, criterion = create_model_and_optimizer(cfg, args)

    best_top1 = 0.0
    global_train_step = 0
    global_val_step = 0

    # 7. 训练循环
    for epoch in range(1, cfg.SOLVER.NUM_EPOCHS + 1):
        # 调整学习率
        adjust_learning_rate_normal(optimizer, epoch, cfg)

        global_train_step, train_loss, train_top1 = \
            train_one_epoch(train_loader, model, device, criterion,
                            optimizer, epoch, writer, cfg, global_train_step)

        global_val_step, val_loss, val_top1 = \
            validate_one_epoch(val_loader, model, device, criterion,
                               epoch, writer, cfg, global_val_step)

        # 按 epoch 保存
        torch.save({
            "epoch": epoch,
            "state_dict": model.state_dict(),
            "best_top1": best_top1,
        }, os.path.join(ckpt_dir, f'model_epoch{epoch}.pth'))

        # 保存最优
        if val_top1 > best_top1:
            best_top1 = val_top1
            torch.save({
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "best_top1": best_top1,
            }, os.path.join(ckpt_dir, 'model_best.pth'))

        print("Epoch {} done. Best Acc@1 so far: {:.3f}".format(epoch, best_top1))

    print("Training finished. Best Top-1 Acc: {:.3f}".format(best_top1))


if __name__ == '__main__':
    main()
