# # train_aurora_catr_hardcode_fix.py
# # 训练：CATR + Aurora-tscam（二分类 ImageFolder）
# # 验证：只评分类 Acc@1/Acc@5，不做定位
# # 修复点：
# # 1) 去掉 lr 缩放（避免 lr 变成 1e-6 学不动）
# # 2) 默认只用分类 CE（禁用辅助损失，避免 MSE shape 广播）
# # 3) Windows DataLoader 稳定设置（num_workers=0, pin_memory=False）
#
# import os
# import time
# import datetime
# from pathlib import Path
# from types import SimpleNamespace
#
# import numpy as np
# import torch
# import torch.nn.functional as F
# import torch.backends.cudnn as cudnn
#
# from torchvision.datasets import ImageFolder
# from timm.models import create_model
# from timm.optim import create_optimizer
# from timm.scheduler import create_scheduler
# from timm.utils import NativeScaler, ModelEma, get_state_dict, accuracy
#
# import utils
# from engine import train_one_epoch_our
# from datasets import build_transform
#
# # ★★★ 必须 import 你注册 @register_model 的那个文件，让 timm 能 create_model(...)
# import models  # <<< 你现在已确认注册在 CDTR/models.py，就用这个
#
#
# # ===================== 你只改这里：数据路径 & 超参 =====================
# def make_args():
#     args = SimpleNamespace()
#
#     args.data_path = r"D:\Study\classification\data\Aurora-tscam"
#     args.output_dir = r"D:\Study\classification\CDTR\result"
#
#     args.nb_classes = 2
#     args.device = "cuda"
#     args.seed = 26
#
#     # ---------- 训练参数 ----------
#     args.batch_size = 16
#     args.epochs = 60
#
#     # Windows：先稳住
#     args.num_workers = 0          # ✅ 关键：避免 shared mapping 1455
#     args.pin_mem = False          # ✅ 关键
#
#     # ---------- 模型 ----------
#     args.model = "deit_small_patch16_224_CATR_cub"
#     args.input_size = 224
#     args.drop = 0.0
#     args.drop_path = 0.1
#
#     # ---------- 优化器 / LR / sched ----------
#     args.opt = "adamw"
#     args.lr = 5e-4                # ✅ 直接用这个，不再缩放到 1e-6
#     args.weight_decay = 0.05
#     args.momentum = 0.9
#     args.opt_eps = 1e-8
#     args.opt_betas = None
#     args.clip_grad = 1.0          # 给个合理的梯度裁剪（0 会让 max_norm=0 -> 不裁）
#
#     args.sched = "cosine"
#     args.warmup_epochs = 1        # ✅ warmup 1 个 epoch 就够
#     args.warmup_lr = 5e-5         # ✅ 别用 1e-6
#     args.min_lr = 1e-6
#     args.decay_epochs = 30
#     args.cooldown_epochs = 10
#     args.decay_rate = 0.1
#     args.lr_noise = None
#     args.lr_noise_pct = 0.67
#     args.lr_noise_std = 1.0
#     args.patience_epochs = 10
#
#     # ---------- build_transform 需要 ----------
#     args.color_jitter = 0.4
#     args.aa = "rand-m9-mstd0.5-inc1"
#     args.train_interpolation = "bicubic"
#     args.reprob = 0.25
#     args.remode = "pixel"
#     args.recount = 1
#
#     # ---------- 分布式兜底 ----------
#     args.dist_url = "env://"
#     args.world_size = 1
#     args.rank = 0
#     args.gpu = 0
#     args.distributed = False
#
#     # EMA（可选）
#     args.model_ema = True
#     args.model_ema_decay = 0.99996
#     args.model_ema_force_cpu = False
#
#     args.start_epoch = 0
#
#     # ---------- 关键开关：只训练分类（强烈建议先 True，确认精度能动） ----------
#     args.CLS_ONLY = True
#
#     # 类别不均衡时可打开（先 False，等你看完 class count 再决定）
#     args.USE_WEIGHTED_SAMPLER = False
#
#     return args
#
#
# # ===================== dataset：ImageFolder + 返回 path（匹配 engine） =====================
# class ImageFolderWithPath(ImageFolder):
#     def __getitem__(self, index):
#         img, target = super().__getitem__(index)
#         path, _ = self.samples[index]
#         return img, target, path
#
#
# def build_dataset_aurora(is_train, args):
#     split = "train" if is_train else "val"
#     root = os.path.join(args.data_path, split)
#     if not os.path.isdir(root):
#         raise FileNotFoundError(f"Split folder not found: {root}")
#     transform = build_transform(is_train, args)
#     ds = ImageFolderWithPath(root, transform=transform)
#
#     if len(ds.classes) != args.nb_classes:
#         print(f"[WARN] dataset classes={ds.classes} -> nb_classes={len(ds.classes)} (override args.nb_classes)")
#         args.nb_classes = len(ds.classes)
#     return ds
#
#
# def get_class_counts(dataset):
#     # ImageFolder samples: list[(path, y)]
#     ys = [y for _, y in dataset.samples]
#     counts = np.bincount(ys, minlength=len(dataset.classes))
#     return counts
#
#
# def build_sampler(dataset_train, args):
#     if getattr(args, "distributed", False):
#         return torch.utils.data.DistributedSampler(dataset_train, shuffle=True)
#
#     if not args.USE_WEIGHTED_SAMPLER:
#         return torch.utils.data.RandomSampler(dataset_train)
#
#     # WeightedRandomSampler：缓解“恒预测多数类”
#     ys = [y for _, y in dataset_train.samples]
#     counts = np.bincount(ys, minlength=args.nb_classes).astype(np.float32)
#     counts[counts == 0] = 1.0
#     class_w = 1.0 / counts
#     sample_w = [class_w[y] for y in ys]
#     sampler = torch.utils.data.WeightedRandomSampler(
#         weights=torch.tensor(sample_w, dtype=torch.double),
#         num_samples=len(sample_w),
#         replacement=True,
#     )
#     return sampler
#
#
# # ===================== 验证：只算分类 Acc@1/Acc@5（不定位） =====================
# @torch.no_grad()
# def evaluate_cls_only(data_loader, model, device, nb_classes):
#     model.eval()
#     top1_sum, top5_sum, n_sum = 0.0, 0.0, 0
#
#     # 二分类 top5 没意义，但保留输出不影响
#     k5 = min(5, nb_classes)
#
#     for batch in data_loader:
#         images, target = batch[0], batch[1]
#         images = images.to(device, non_blocking=True)
#         target = target.to(device, non_blocking=True)
#
#         with torch.cuda.amp.autocast():
#             out = model(images)
#             logits = out[0] if isinstance(out, (tuple, list)) else out
#
#         acc1, acc5 = accuracy(logits, target, topk=(1, k5))
#         bs = images.size(0)
#         top1_sum += acc1.item() * bs
#         top5_sum += acc5.item() * bs
#         n_sum += bs
#
#     return {"acc1": top1_sum / max(n_sum, 1), "acc5": top5_sum / max(n_sum, 1)}
#
#
# # ===================== 关键：把 get_loss 改成“只用分类 CE” =====================
# def patch_cls_only_get_loss(model_without_ddp):
#     """
#     engine.train_one_epoch_our 会调用:
#       (loss, learn_weights, loss_list) = model.module.get_loss(x_logits, attn_logits, targets)
#     这里把 get_loss 替换成：只训练分类 CrossEntropy，其他 loss 置 0。
#     """
#     def _get_loss_cls_only(x_logits, attn_logits, targets):
#         # x_logits 可能是 logits，也可能是 tuple/list
#         logits = x_logits[0] if isinstance(x_logits, (tuple, list)) else x_logits
#         loss_x = F.cross_entropy(logits, targets)
#
#         z = loss_x.detach() * 0.0
#         loss_list = [loss_x, z, z, z]   # 保持 4 项日志不报错
#         learn_weights = []             # 不打印学习权重
#         return loss_x, learn_weights, loss_list
#
#     model_without_ddp.get_loss = _get_loss_cls_only
#
#
# def main():
#     args = make_args()
#     utils.init_distributed_mode(args)
#     Path(args.output_dir).mkdir(parents=True, exist_ok=True)
#
#     device = torch.device(args.device)
#     seed = args.seed + utils.get_rank()
#     torch.manual_seed(seed)
#     np.random.seed(seed)
#     cudnn.benchmark = True
#
#     # data
#     dataset_train = build_dataset_aurora(True, args)
#     dataset_val = build_dataset_aurora(False, args)
#
#     # 打印类别分布（看是否不均衡）
#     train_counts = get_class_counts(dataset_train)
#     val_counts = get_class_counts(dataset_val)
#     print(f"[INFO] train class counts: {train_counts}  classes={dataset_train.classes}")
#     print(f"[INFO] val   class counts: {val_counts}  classes={dataset_val.classes}")
#
#     sampler_train = build_sampler(dataset_train, args)
#     sampler_val = torch.utils.data.SequentialSampler(dataset_val)
#
#     data_loader_train = torch.utils.data.DataLoader(
#         dataset_train,
#         sampler=sampler_train,
#         batch_size=args.batch_size,
#         num_workers=args.num_workers,
#         pin_memory=args.pin_mem,
#         drop_last=True,
#     )
#     data_loader_val = torch.utils.data.DataLoader(
#         dataset_val,
#         sampler=sampler_val,
#         batch_size=args.batch_size,
#         num_workers=0,
#         pin_memory=False,
#         drop_last=False,
#     )
#
#     # model
#     print(f"[INFO] create_model: {args.model}, num_classes={args.nb_classes}")
#     model = create_model(
#         args.model,
#         pretrained=False,
#         num_classes=args.nb_classes,
#         drop_rate=args.drop,
#         drop_path_rate=args.drop_path,
#     ).to(device)
#
#     # engine 里写死 model.module.get_loss -> 必须有 .module
#     if not getattr(args, "distributed", False):
#         model = torch.nn.DataParallel(model)
#         model_without_ddp = model.module
#     else:
#         model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
#         model_without_ddp = model.module
#
#     # ✅ 默认：只训练分类（先让 acc 动起来）
#     if getattr(args, "CLS_ONLY", False):
#         print("[INFO] CLS_ONLY=True -> patch model.get_loss to CrossEntropy only (disable aux losses).")
#         patch_cls_only_get_loss(model_without_ddp)
#
#     # EMA
#     model_ema = None
#     if args.model_ema:
#         model_ema = ModelEma(
#             model_without_ddp,
#             decay=args.model_ema_decay,
#             device="cpu" if args.model_ema_force_cpu else "",
#             resume="",
#         )
#
#     # optimizer / scheduler / scaler
#     # ✅ 不再做 lr 缩放（你之前 lr 被缩到 1e-6）
#     optimizer = create_optimizer(args, model_without_ddp)
#     lr_scheduler, _ = create_scheduler(args, optimizer)
#     loss_scaler = NativeScaler()
#
#     print(f"[INFO] Start training: epochs={args.epochs}, output_dir={args.output_dir}")
#     best_acc1 = -1.0
#     start_time = time.time()
#
#     for epoch in range(args.start_epoch, args.epochs):
#         if getattr(args, "distributed", False) and hasattr(sampler_train, "set_epoch"):
#             sampler_train.set_epoch(epoch)
#
#         train_one_epoch_our(
#             model=model,
#             data_loader=data_loader_train,
#             optimizer=optimizer,
#             device=device,
#             epoch=epoch,
#             loss_scaler=loss_scaler,
#             max_norm=args.clip_grad if args.clip_grad else 0,
#             model_ema=model_ema,
#             mixup_fn=None,
#             set_training_mode=True,
#             args=args,
#         )
#
#         lr_scheduler.step(epoch)
#
#         val_stats = evaluate_cls_only(data_loader_val, model, device, args.nb_classes)
#         print(f"[VAL] epoch={epoch+1:03d}  acc1={val_stats['acc1']:.4f}  acc5={val_stats['acc5']:.4f}")
#
#         if val_stats["acc1"] > best_acc1:
#             best_acc1 = val_stats["acc1"]
#             ckpt_path = os.path.join(args.output_dir, "model_best.pth")
#             utils.save_on_master(
#                 {
#                     "model": model_without_ddp.state_dict(),
#                     "optimizer": optimizer.state_dict(),
#                     "lr_scheduler": lr_scheduler.state_dict(),
#                     "epoch": epoch,
#                     "model_ema": get_state_dict(model_ema),
#                     "scaler": loss_scaler.state_dict(),
#                     "args": vars(args),
#                     "best_acc1": best_acc1,
#                 },
#                 ckpt_path,
#             )
#             print(f"[SAVE] best -> {ckpt_path}  best_acc1={best_acc1:.4f}")
#
#     total_time = time.time() - start_time
#     print("Training time:", str(datetime.timedelta(seconds=int(total_time))))
#     print("Best Acc@1:", best_acc1)
#
#
# if __name__ == "__main__":
#     main()
# train_no_warmup_no_scale.py
# 关 warmup + 去掉 /512 lr 缩放，验证只算分类
# 数据集：ImageFolder 结构 data_path/train/0,1 和 data_path/val/0,1

import os
import time
import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.backends.cudnn as cudnn

from torchvision.datasets import ImageFolder
from timm.models import create_model
from timm.optim import create_optimizer
from timm.scheduler import create_scheduler
from timm.utils import NativeScaler, ModelEma, get_state_dict, accuracy

import utils
from engine import train_one_epoch_our
from datasets import build_transform

# ✅ 关键：触发 @register_model，让 timm 能识别 deit_small_patch16_224_CATR_cub
import models


# ===================== 你只改这里：数据路径 & 超参 =====================
def make_args():
    args = SimpleNamespace()

    # ---------- sched 相关（timm 需要这些字段）----------
    args.cooldown_epochs = 0  # ✅ 必须有
    args.decay_epochs = 30  # ✅ 有些 sched 会用
    args.decay_rate = 0.1  # ✅ 有些 sched 会用

    # 数据集根目录：包含 train/ 和 val/
    args.data_path = r"D:\Study\classification\data\Aurora-tscam"   # <<< 改这里
    args.output_dir = r"D:\Study\classification\CDTR\result"        # <<< 改这里

    args.nb_classes = 2
    args.device = "cuda"
    args.seed = 26

    # ---------- 训练 ----------
    args.batch_size = 16
    args.epochs = 60

    # Windows：稳一点（你之前 1455 就是这里）
    args.num_workers = 0
    args.pin_mem = False

    # ---------- 模型 ----------
    args.model = "deit_small_patch16_224_CATR_cub"
    args.input_size = 224
    args.drop = 0.0
    args.drop_path = 0.1

    # ---------- 优化器 / LR / sched ----------
    args.opt = "adamw"
    args.lr = 5e-4                  # ✅ 不再 /512 缩放
    args.weight_decay = 0.05
    args.momentum = 0.9
    args.opt_eps = 1e-8
    args.opt_betas = None
    args.clip_grad = 1.0

    args.sched = "cosine"
    args.warmup_epochs = 0          # ✅ 关 warmup
    args.warmup_lr = args.lr        # ✅ 避免 timm 某些版本依赖 warmup_lr 字段
    args.min_lr = 1e-6

    # ---------- build_transform 需要 ----------
    args.color_jitter = 0.4
    args.aa = "rand-m9-mstd0.5-inc1"
    args.train_interpolation = "bicubic"
    args.reprob = 0.25
    args.remode = "pixel"
    args.recount = 1

    # ---------- 分布式兜底 ----------
    args.dist_url = "env://"
    args.world_size = 1
    args.rank = 0
    args.gpu = 0
    args.distributed = False
    args.start_epoch = 0

    # EMA（可选）
    args.model_ema = True
    args.model_ema_decay = 0.99996
    args.model_ema_force_cpu = False

    return args


# ===================== dataset：ImageFolder + 返回 path（匹配 engine） =====================
class ImageFolderWithPath(ImageFolder):
    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        path, _ = self.samples[index]
        return img, target, path


def build_dataset_aurora(is_train, args):
    split = "train" if is_train else "val"
    root = os.path.join(args.data_path, split)
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Split folder not found: {root}")

    transform = build_transform(is_train, args)
    ds = ImageFolderWithPath(root, transform=transform)

    if len(ds.classes) != args.nb_classes:
        print(f"[WARN] dataset classes={ds.classes} -> override nb_classes={len(ds.classes)}")
        args.nb_classes = len(ds.classes)
    return ds


def get_class_counts(dataset):
    ys = [y for _, y in dataset.samples]
    return np.bincount(ys, minlength=len(dataset.classes))


# ===================== 验证：按训练一致 forward 拿 x_logits =====================
@torch.no_grad()
def evaluate_cls_only(data_loader, model, device, nb_classes):
    model.eval()
    top1_sum, top5_sum, n_sum = 0.0, 0.0, 0
    k5 = min(5, nb_classes)

    for batch in data_loader:
        images, target = batch[0], batch[1]
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            out = model(images, targets=target)  # ✅ 和训练一致
            # 训练阶段是：x_logits, attn_logits = model(...)
            if isinstance(out, (tuple, list)):
                x_logits = out[0]
            else:
                x_logits = out

        acc1, acc5 = accuracy(x_logits, target, topk=(1, k5))
        bs = images.size(0)
        top1_sum += acc1.item() * bs
        top5_sum += acc5.item() * bs
        n_sum += bs

    return {"acc1": top1_sum / max(n_sum, 1), "acc5": top5_sum / max(n_sum, 1)}


def main():
    args = make_args()
    utils.init_distributed_mode(args)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    seed = args.seed + utils.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # data
    dataset_train = build_dataset_aurora(True, args)
    dataset_val = build_dataset_aurora(False, args)

    print(f"[INFO] train class counts: {get_class_counts(dataset_train)}  classes={dataset_train.classes}")
    print(f"[INFO] val   class counts: {get_class_counts(dataset_val)}  classes={dataset_val.classes}")

    sampler_train = torch.utils.data.RandomSampler(dataset_train)
    sampler_val = torch.utils.data.SequentialSampler(dataset_val)

    data_loader_train = torch.utils.data.DataLoader(
        dataset_train,
        sampler=sampler_train,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=args.pin_mem,
        drop_last=True,
    )
    data_loader_val = torch.utils.data.DataLoader(
        dataset_val,
        sampler=sampler_val,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )

    # model
    print(f"[INFO] create_model: {args.model}, num_classes={args.nb_classes}")
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.nb_classes,
        drop_rate=args.drop,
        drop_path_rate=args.drop_path,
    ).to(device)

    # engine.train_one_epoch_our 用 model.module.get_loss，所以必须有 .module
    if not getattr(args, "distributed", False):
        model = torch.nn.DataParallel(model)
        model_without_ddp = model.module
    else:
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu])
        model_without_ddp = model.module

    # EMA
    model_ema = None
    if args.model_ema:
        model_ema = ModelEma(
            model_without_ddp,
            decay=args.model_ema_decay,
            device="cpu" if args.model_ema_force_cpu else "",
            resume="",
        )

    # optimizer / scheduler / scaler
    # ✅ 不做 /512 lr scaling（你要求的）
    optimizer = create_optimizer(args, model_without_ddp)
    lr_scheduler, _ = create_scheduler(args, optimizer)
    loss_scaler = NativeScaler()

    print(f"[INFO] Start training: epochs={args.epochs}, output_dir={args.output_dir}")
    best_acc1 = -1.0
    start_time = time.time()

    for epoch in range(args.start_epoch, args.epochs):
        # train
        train_one_epoch_our(
            model=model,
            data_loader=data_loader_train,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            loss_scaler=loss_scaler,
            max_norm=args.clip_grad if args.clip_grad else 0,
            model_ema=model_ema,
            mixup_fn=None,
            set_training_mode=True,
            args=args,
        )

        # scheduler（按 epoch step）
        lr_scheduler.step(epoch)

        # val
        val_stats = evaluate_cls_only(data_loader_val, model, device, args.nb_classes)
        print(f"[VAL] epoch={epoch+1:03d}  acc1={val_stats['acc1']:.4f}  acc5={val_stats['acc5']:.4f}")

        # save best
        if val_stats["acc1"] > best_acc1:
            best_acc1 = val_stats["acc1"]
            ckpt_path = os.path.join(args.output_dir, "model_best.pth")
            utils.save_on_master(
                {
                    "model": model_without_ddp.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "lr_scheduler": lr_scheduler.state_dict(),
                    "epoch": epoch,
                    "model_ema": get_state_dict(model_ema),
                    "scaler": loss_scaler.state_dict(),
                    "args": vars(args),
                    "best_acc1": best_acc1,
                },
                ckpt_path,
            )
            print(f"[SAVE] best -> {ckpt_path}  best_acc1={best_acc1:.4f}")

    total_time = time.time() - start_time
    print("Training time:", str(datetime.timedelta(seconds=int(total_time))))
    print("Best Acc@1:", best_acc1)


if __name__ == "__main__":
    main()
