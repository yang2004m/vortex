import os
import numpy as np
import shutil
import torch
from sklearn.metrics import average_precision_score
from datasets.cub import CUBDataset
from datasets.imagenet import ImageNetDataset
from datasets.aurora import AURORADataset

#  正式代码 1205封存
# def creat_data_loader(cfg, root_dir):
#     """ Create data_loaders for training and validation
#     :param cfg: hyperparameter configuration
#     :param root_dir: dataset root path
#     :return:
#     """
#     print('==> Preparing data...')
#     if cfg.DATA.DATASET == 'CUB':
#         train_loader = torch.utils.data.DataLoader(
#             CUBDataset(root=root_dir, cfg=cfg, is_train=True),
#             batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True, num_workers=cfg.BASIC.NUM_WORKERS, pin_memory=True)
#         val_loader = torch.utils.data.DataLoader(
#             CUBDataset(root=root_dir, cfg=cfg, is_train=False),
#             batch_size=cfg.TEST.BATCH_SIZE, shuffle=False, num_workers=cfg.BASIC.NUM_WORKERS, pin_memory=True)
#     elif cfg.DATA.DATASET == 'ImageNet':
#         train_loader = torch.utils.data.DataLoader(
#             ImageNetDataset(root=root_dir, cfg=cfg, is_train=True),
#             batch_size=cfg.TRAIN.BATCH_SIZE, shuffle=True, num_workers=cfg.BASIC.NUM_WORKERS, pin_memory=True)
#         val_loader = torch.utils.data.DataLoader(
#             ImageNetDataset(root=root_dir, cfg=cfg, is_train=False),
#             batch_size=cfg.TEST.BATCH_SIZE, shuffle=False, num_workers=cfg.BASIC.NUM_WORKERS, pin_memory=True)
#
#     print('done!')
#     return train_loader, val_loader

def creat_data_loader(cfg, root_dir):
    """ Create data_loaders for training and validation
    :param cfg: hyperparameter configuration
    :param root_dir: dataset root path
    :return:
    """
    print('==> Preparing data...')
    if cfg.DATA.DATASET == 'AURORA':
        # 1. 分类训练集
        train_dataset = torch.utils.data.DataLoader(
            AURORADataset(root=root_dir, cfg=cfg, is_train=True, is_localize=False, default_loc_label=1),
            batch_size=cfg.TEST.BATCH_SIZE, shuffle=False, num_workers=cfg.BASIC.NUM_WORKERS, pin_memory=True)
        # 2. 纯分类验证集（无定位）
        cls_val_dataset = torch.utils.data.DataLoader(
            AURORADataset(root=root_dir, cfg=cfg, is_train=False, is_localize=False, default_loc_label=1),
            batch_size=cfg.TEST.BATCH_SIZE, shuffle=False, num_workers=cfg.BASIC.NUM_WORKERS, pin_memory=True)
        # 3. 定位验证集（带bbox）
        loc_val_dataset = torch.utils.data.DataLoader(
            AURORADataset(root=root_dir, cfg=cfg, is_train=False, is_localize=True, default_loc_label=1),
            batch_size=cfg.TEST.BATCH_SIZE, shuffle=False, num_workers=cfg.BASIC.NUM_WORKERS, pin_memory=True)

    print('done!')
    return train_dataset, cls_val_dataset, loc_val_dataset

def str_gpus(ids):
    str_ids = ''
    for id in ids:
        str_ids =  str_ids + str(id)
        str_ids =  str_ids + ','

    return str_ids


def map_sklearn(labels, results):
    map = average_precision_score(labels, results, average="micro")
    return map


def adjust_learning_rate(optimizer, epoch, cfg):
    """"Sets the learning rate to the initial LR decayed by lr_factor"""
    lr_decay = cfg.SOLVER.LR_FACTOR**(sum(epoch > np.array(cfg.SOLVER.LR_STEPS)))
    lr = cfg.SOLVER.START_LR * lr_decay
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr * param_group['lr_mult']


def adjust_learning_rate_normal(optimizer, epoch, cfg):
    """ Adjust the learning rate of model parameters
    :param optimizer: optimizer (e.g. SGD, AdamW, Adam)
    :param epoch: training epoch
    :param cfg: hyperparameter configuration
    :return:
    """
    e = False
    for step in cfg.SOLVER.LR_STEPS[::-1]:
        if epoch % step == 0:
            e = True
            break
    lr_decay = cfg.SOLVER.LR_FACTOR
    if e:
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_decay * param_group['lr']


def save_checkpoint(state, save_dir, epoch, is_best):
    filename = os.path.join(save_dir, 'ckpt_'+str(epoch)+'.pth.tar')
    torch.save(state, filename)
    if is_best:
        best_name = os.path.join(save_dir, 'model_best.pth.tar')
        shutil.copyfile(filename, best_name)


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

## 原始
# def accuracy(output, target, topk=(1,)):
#     """ Computes the precision@k for the specified values of k
#     :param output: tensor of shape B x K, predicted logits of image from model
#     :param target: tensor of shape B X 1, ground-truth logits of image
#     :param topk: top predictions
#     :return: list of precision@k
#     """
#     maxk = max(topk)
#     batch_size = target.size(0)
#
#     _, pred = output.topk(maxk, 1, True, True)
#     pred = pred.t()
#     correct = pred.eq(target.view(1, -1).expand_as(pred))
#
#     res = []
#     for k in topk:
#         correct_k = correct[:k].reshape(-1).float().sum(0)
#         res.append(correct_k.mul_(100.0 / batch_size))
#     return res

##修改后
def accuracy(output, target, topk=(1,)):
    """计算topk准确率（修复：自动限制maxk不超过输出维度）"""
    with torch.no_grad():
        # 新增：获取模型输出的类别数（output的第二维）
        num_classes = output.size(1)
        # 修正maxk：取topk中的最大值，但不超过类别数
        maxk = min(max(topk), num_classes)
        batch_size = target.size(0)

        # 如果maxk为0（理论上不会发生），直接返回0
        if maxk == 0:
            return [0.0] * len(topk)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            # 修复：如果k超过类别数，取num_classes
            k = min(k, num_classes)
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size).item())
        return res


def list2acc(results_list):
    """
    :param results_list: list contains 0 and 1
    :return: accuarcy
    """
    # 新增：空列表时返回0.0，避免除以零
    if len(results_list) == 0:
        return 0.0
    accuracy = results_list.count(1) / len(results_list)
    return accuracy