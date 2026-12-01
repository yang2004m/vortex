# aurora_catr.py
import math
import torch
import torch.nn as nn
from functools import partial
from einops import rearrange
from timm.models.registry import register_model

# 你工程里的 ViT 基类（按你写法）
from VIT.models.VIT import VisionTransformer, _cfg
from VIT.models import att_CNN

__all__ = [
    "aurora_catr_440_p22",
]


class AutomaticWeightedLoss(nn.Module):
    """自动学习多loss权重（和你 txt 一样）"""
    def __init__(self, num=4):
        super().__init__()
        self.params = nn.Parameter(torch.ones(num, requires_grad=True))

    def forward(self, *losses):
        loss_sum = 0.0
        for i, L in enumerate(losses):
            loss_sum += 0.5 / (self.params[i] ** 2) * L + torch.log(1 + self.params[i] ** 2)
        return loss_sum, self.params


class AuroraCATR(VisionTransformer):
    """
    CATR 风格（对齐你 txt）：
      - 主分类分支：head_conv -> GAP -> x_logits
      - 注意力分支：att_layer + att_cls -> GAP -> attn_logits
      - learning-map 分支：block0..block(depth-1) -> cat -> block_catconv -> pre_map
      - 损失：CE + CE + sparse(分位阈值) + MSE(pre_map, attn_map)
    """
    def __init__(
        self,
        img_size=440,
        patch_size=22,
        in_chans=1,
        num_classes=2,
        embed_dim=512,
        depth=8,
        num_heads=8,
        mlp_ratio=4.0,
        qkv_bias=True,
        norm_layer=None,
        # ===== sparse quantile params =====
        sparse_q=0.25,        # 分位点 q
        sparse_keep="low",    # "low": 清零大于阈值（原版风格）；"high": 只保留大于阈值（top-q）
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            norm_layer=norm_layer,
        )

        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        self.num_heads = num_heads

        self.sparse_q = float(sparse_q)
        self.sparse_keep = str(sparse_keep)

        # ===== 主分类 head：Conv2d -> GAP -> logits （对齐 txt 的 self.head 思路）=====
        self.head_conv = nn.Conv2d(embed_dim, num_classes, kernel_size=3, stride=1, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # ===== 注意力分支：把 (depth*num_heads) 通道的注意力堆叠喂给 CNN =====
        in_att_ch = depth * num_heads
        self.att_layer = att_CNN.cnn(in_att_ch, num_classes, c_base=8)
        self.att_cls = nn.Conv2d(num_classes, num_classes, kernel_size=1, padding=0, bias=False)

        # ===== learning-map 分支：block0..block(depth-1) =====
        self.block_list = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(num_heads, 1, kernel_size=1, padding=0, bias=False),
                nn.BatchNorm2d(1),
                nn.LeakyReLU(inplace=True),
            ) for _ in range(depth)
        ])
        self.block_catconv = nn.Conv2d(depth, 1, kernel_size=3, padding=1, bias=False)
        self.block_catbn = nn.BatchNorm2d(1)

        # ===== losses =====
        self.loss_ce = nn.CrossEntropyLoss()
        self.loss_mse = nn.MSELoss()
        self.awl = AutomaticWeightedLoss(num=4)

        # buffers (for loss)
        self.attn_map = None   # (B, gh, gw)
        self.pre_map = None    # (B, 1, gh, gw)

        # init
        self.head_conv.apply(self._init_weights)

    def forward_features(self, x):
        """
        输出：
          x_cls:   (B, C)
          x_patch: (B, P, C)   P=gh*gw
          attn_weights: list length=depth, each (B, num_heads, N, N)
        """
        B = x.shape[0]
        x = self.patch_embed(x)                    # (B, P, C)

        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)      # (B, 1+P, C)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        attn_weights = []
        # ✅ 这里严格迭代 transformer blocks（VisionTransformer 自带 self.blocks）
        for blk in self.blocks:
            x, weights = blk(x)                    # weights: (B, H, N, N)
            attn_weights.append(weights)

        x = self.norm(x)
        return x[:, 0], x[:, 1:], attn_weights

    def forward(self, x, targets=None, return_cam=False):
        x_cls, x_patch, attn_weights = self.forward_features(x)

        n, p, c = x_patch.shape
        gh = gw = int(math.sqrt(p))
        assert gh * gw == p, f"patch token number {p} is not a square"

        # ===== attention map (伪标签) : cls -> patch =====
        attn_stack = torch.stack(attn_weights)                 # (D, B, H, N, N)
        attn_meanD = torch.mean(attn_stack, dim=0)             # (B, H, N, N)
        attn_sumH = attn_meanD.sum(1)                          # (B, N, N)
        self.attn_map = attn_sumH[:, 0, 1:].reshape([n, gh, gw])  # (B, gh, gw)

        # ===== 主分类 logits =====
        feat = x_patch.reshape(n, gh, gw, c).permute(0, 3, 1, 2).contiguous()  # (B,C,gh,gw)
        cls_map = self.head_conv(feat)                                         # (B,2,gh,gw)
        x_logits = self.avgpool(cls_map).squeeze(-1).squeeze(-1)               # (B,2)

        # ===== 注意力分支 logits =====
        # cls->patch 注意力向量重排成 (B, D*H, gh, gw)
        attn_merge = rearrange(
            attn_stack[..., 0, 1:], "d b h (hi wi) -> b (d h) hi wi", hi=gh
        )
        attn_out1 = self.att_layer(attn_merge)           # (B,2,gh,gw)
        attn_out2 = self.att_cls(attn_out1)              # (B,2,gh,gw)
        attn_logits = self.avgpool(attn_out2).squeeze(-1).squeeze(-1)  # (B,2)

        # ===== learning-map：每层 head map -> 1通道，拼起来 -> 1通道 pre_map =====
        attn_head = rearrange(attn_stack[..., 0, 1:], "d b h (hi wi) -> d b h hi wi", hi=gh)  # (D,B,H,gh,gw)
        per_layer = [self.block_list[i](attn_head[i]) for i in range(self.depth)]             # D*(B,1,gh,gw)
        x_block = torch.sigmoid(self.block_catbn(self.block_catconv(torch.cat(per_layer, dim=1))))
        self.pre_map = x_block   # (B,1,gh,gw)

        # 训练默认只给分类分支 logits（和你 txt 一致）
        if self.training and (not return_cam):
            return x_logits, attn_logits

        # 推理/可视化：给 cams
        cams = attn_sumH[:, 0, 1:].reshape([n, gh, gw]).unsqueeze(1)  # (B,1,gh,gw)
        cams = cams * (cls_map.detach() + attn_out2.detach())
        return x_logits, cams, x_block

    def get_loss(self, x_logits, attn_logits, targets):
        # 1) 两个分类交叉熵
        loss_x = self.loss_ce(x_logits, targets)
        loss_csm = self.loss_ce(attn_logits, targets)

        # 2) 稀疏：分位阈值（重点）
        attn = self.attn_map                     # (B, gh, gw)
        B, gh, gw = attn.shape
        flat = attn.flatten(1)                   # (B, gh*gw)
        v, _ = flat.sort(dim=1)                  # 小->大

        idx = int((gh * gw) * self.sparse_q)
        idx = max(0, min(idx, gh * gw - 1))
        thr = v[:, idx].view(B, 1, 1)

        if self.sparse_keep == "low":
            # 原版风格：清零大于阈值的，只保留低响应
            attn_kept = torch.where(attn > thr, torch.zeros_like(attn), attn)
        else:
            # 更直观 top-q：只保留大于阈值的高响应
            attn_kept = torch.where(attn > thr, attn, torch.zeros_like(attn))

        loss_ocm_s = attn_kept.sum() / float(gh * gw)

        # 3) 对齐：pre_map vs 伪标签 attn_map
        pre_map_label = attn.detach()
        loss_ocm_a = self.loss_mse(self.pre_map.squeeze(1), pre_map_label)

        # 4) 自动加权融合
        loss, params = self.awl(loss_x, loss_csm, loss_ocm_s, loss_ocm_a)
        return loss, params, [loss_x, loss_csm, loss_ocm_s, loss_ocm_a]


@register_model
def aurora_catr_440_p22(pretrained=False, **kwargs):
    """
    工厂函数：训练脚本里直接 from aurora_catr import aurora_catr_440_p22
    """
    model = AuroraCATR(
        img_size=224,
        patch_size=16,
        num_classes=2,
        embed_dim=384,
        depth=12,
        num_heads=6,
        mlp_ratio=4.0,
        qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
        sparse_q=kwargs.pop("sparse_q", 0.25),
        sparse_keep=kwargs.pop("sparse_keep", "low"),
    )
    model.default_cfg = _cfg(
        num_classes=2,
        input_size=(3, 224, 224),   # ✅ 改这里
        mean=[0.485, 0.456, 0.406], # ✅ 改这里
        std=[0.229, 0.224, 0.225],  # ✅ 改这里
        crop_pct=1.0,
        interpolation="bicubic",
    )
    return model
