import torch
import torch.nn as nn
from functools import partial


from .vision_transformer import VisionTransformer, _cfg
from timm.models.registry import register_model

from timm.models.layers import DropPath, to_2tuple, trunc_normal_
import math

__all__ = [
    'deit_tscam_tiny_patch16_224', 'deit_tscam_small_patch16_224', 'deit_tscam_base_patch16_224',
]



# class TSCAM(VisionTransformer):
#     def __init__(self, *args,  pretrained_cfg=None, **kwargs):
#         super().__init__(*args, **kwargs)
#         self.head = nn.Conv2d(self.embed_dim, self.num_classes, kernel_size=3, stride=1, padding=1)
#         self.avgpool = nn.AdaptiveAvgPool2d(1)
#
#         self.head.apply(self._init_weights)
#
#     def forward_features(self, x):
#         # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
#         # with slight modifications to return patch embedding outputs
#         B = x.shape[0]
#         x = self.patch_embed(x)
#
#         cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
#         x = torch.cat((cls_tokens, x), dim=1)
#         x = x + self.pos_embed
#         x = self.pos_drop(x)
#         attn_weights = []
#         for blk in self.blocks:
#             x, weights = blk(x)
#             attn_weights.append(weights)
#
#         x = self.norm(x)
#         return x[:, 0], x[:, 1:], attn_weights
#
#     def forward(self, x, return_cam=False):
#         x_cls, x_patch, attn_weights = self.forward_features(x)
#         n, p, c = x_patch.shape
#         x_patch = torch.reshape(x_patch, [n, int(p**0.5), int(p**0.5), c])
#         x_patch = x_patch.permute([0, 3, 1, 2])
#         x_patch = x_patch.contiguous()
#         x_patch = self.head(x_patch)
#         x_logits = self.avgpool(x_patch).squeeze(3).squeeze(2)
#
#         if self.training:
#             return x_logits
#         else:
#             attn_weights = torch.stack(attn_weights)        # 12 * B * H * N * N
#             attn_weights = torch.mean(attn_weights, dim=2)  # 12 * B * N * N
#
#             feature_map = x_patch.detach().clone()    # B * C * 14 * 14
#             n, c, h, w = feature_map.shape
#             #cams = attn_weights.mean(0).mean(1)[:, 1:].reshape([n, h, w]).unsqueeze(1)
#             #cams = attn_weights[:-1].sum(0)[:, 0, 1:].reshape([n, h, w]).unsqueeze(1)
#             #cams = attn_weights.sum(0)[:][:, 1:, 1:].sum(1).reshape([n, h, w]).unsqueeze(1)
#             cams = attn_weights.sum(0)[:, 0, 1:].reshape([n, h, w]).unsqueeze(1)
#             cams = cams * feature_map                           # B * C * 14 * 14
#
#             return x_logits, cams



# ###p2模型 小论文代码 1.空间+通道 2.通道调控空间
# class Mlp(nn.Module):
#     def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
#         super().__init__()
#         out_features = out_features or in_features
#         hidden_features = hidden_features or in_features
#         self.fc1 = nn.Linear(in_features, hidden_features)
#         self.act = act_layer()
#         self.fc2 = nn.Linear(hidden_features, out_features)
#         self.drop = nn.Dropout(drop)
#
#     def forward(self, x):
#         x = self.fc1(x)
#         x = self.act(x)
#         x = self.drop(x)
#         x = self.fc2(x)
#         x = self.drop(x)
#         return x
#
#
# class BasicBlock(nn.Module):
#     def __init__(self, in_channels, out_channels, stride=1):
#         super(BasicBlock, self).__init__()
#
#         self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
#         self.bn1 = nn.BatchNorm2d(out_channels)
#         self.relu = nn.ReLU(inplace=True)
#         self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
#         self.bn2 = nn.BatchNorm2d(out_channels)
#
#         self.shortcut = nn.Sequential()
#         if stride != 1 or in_channels != out_channels:
#             self.shortcut = nn.Sequential(
#                 nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
#                 nn.BatchNorm2d(out_channels)
#             )
#
#     def forward(self, x):
#         identity = x
#
#         out = self.conv1(x)
#         out = self.bn1(out)
#         out = self.relu(out)
#
#         out = self.conv2(out)
#         out = self.bn2(out)
#
#         out += self.shortcut(identity)
#         out = self.relu(out)
#
#         return out
#
# # -------------------------
# # Spatial Attention
# # -------------------------
#
# class Attention(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., vis=False):
#         super().__init__()
#         self.vis = vis
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
#         self.scale = qk_scale or head_dim ** -0.5
#
#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)
#
#     def forward(self, x):
#         B, N, C = x.shape
#         qkv=self.qkv(x)
#         qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)
#
#         attn = (q @ k.transpose(-2, -1)) * self.scale
#         attn = attn.softmax(dim=-1)
#         # weights = attn if self.vis else None
#         weights = attn
#         attn = self.attn_drop(attn)
#
#         x = (attn @ v).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#
#         s = self.scale
#         return x, weights, q, k, s
#         # return x, weights
#
#
# # -------------------------
# # Channel Attention (head_dim 上的注意力矩阵)
# # -------------------------
# class Attention_chan(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., vis=False):
#         super().__init__()
#         self.vis = vis
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
#
#         self.scale = qk_scale or head_dim ** -0.5
#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)
#
#     def forward(self, x):
#         B, N, C = x.shape
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)
#
#         attn = (q.transpose(-2, -1) @ k) * self.scale
#         attn = attn.softmax(dim=-1)
#         weights2 = attn.transpose(-2, -1)
#         attn = self.attn_drop(attn)
#
#         x = (v @ attn.transpose(-2, -1)).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x, weights2
#
#
#
# # -------------------------
# # Channel Attention (head_dim 上的注意力矩阵)
# # -------------------------
# ##用的这段代码
# class Attention_chan2(nn.Module):
#     def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., vis=False):
#         super().__init__()
#         self.vis = vis
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
#
#         self.scale = qk_scale or head_dim ** -0.5
#         self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)
#
#     def forward(self, x):
#         # x: [B, N, C]
#         B, N, C = x.shape
#
#         # 正确的 qkv 拆分：按 C 维拆 head（保证 C % num_heads == 0）
#         qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
#         q, k, v = qkv[0], qkv[1], qkv[2]  # [B, heads, N, head_dim]
#
#         # 通道注意力：在 head_dim 上做注意力 -> [B, heads, head_dim, head_dim]
#         attn = (q.transpose(-2, -1) @ k) * self.scale
#         attn = attn.softmax(dim=-1)
#         weights2 = attn  # 保留给 Block2 的 eval 分支用
#         attn = self.attn_drop(attn)
#
#         # 回写到 token 表示
#         x = (v @ attn.transpose(-2, -1)).transpose(1, 2).reshape(B, N, C)
#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x, weights2
#
#
# # class Block_spacha(nn.Module):
# class Block(nn.Module):
#
#     def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
#                  drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, vis=False):
#         super().__init__()
#         self.norm1 = norm_layer(dim)
#         self.attn = Attention(
#             dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
#             vis=vis)
#         # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#         self.norm2 = norm_layer(dim)
#         self.norm3 = norm_layer(dim)
#         mlp_hidden_dim = int(dim * mlp_ratio)
#         self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
#         self.attn_chan = Attention_chan(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
#                                         attn_drop=attn_drop, proj_drop=drop, vis=vis)
#
#     def forward(self, x):
#         o, weights,q,k,s= self.attn(self.norm1(x))
#         x1 = x + o
#
#         # class token分离
#         ct = torch.unsqueeze(x1[:, 0, :], dim=1)
#         t = x1[:, 1:, :]
#         # channel attention
#         # o2, weights2 = self.attn_chan(self.norm3(t))
#         # x2 = t + o2
#         # x2 = torch.cat((ct, x2), dim=1)
#
#         o2, weights2 = self.attn_chan(self.norm3(x1))
#         x2 = x1 + o2
#         x = x + self.drop_path(x2)
#         x = x + self.drop_path(self.mlp(self.norm2(x)))
#         #
#         if self.training:
#             return x
#         else :
#             q = q @ weights2
#             k = k @ weights2
#             new_weight = (q @ k.transpose(-2, -1)) * s
#             new_weight = new_weight.softmax(dim=-1)
#
#             # return x, new_weight
#             return x, weights
#
# # -------------------------
# # Block2: 空间 + 通道(调控 q/k) -> 新空间权重
# # -------------------------
# class Block2(nn.Module):
#     def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
#                  drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, vis=False):
#         super().__init__()
#         self.norm1 = norm_layer(dim)
#         self.attn = Attention(
#             dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
#             vis=vis)
#         # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
#         self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
#         self.norm2 = norm_layer(dim)
#         self.norm3 = norm_layer(dim)
#         mlp_hidden_dim = int(dim * mlp_ratio)
#         self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
#         self.attn_chan = Attention_chan2(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
#                                         attn_drop=attn_drop, proj_drop=drop, vis=vis)
#
#     def forward(self, x):
#         #spatial attention
#         o, weights,q,k,s= self.attn(self.norm1(x))  ##空间注意力的 q 和 k 提取
#
#         x1 = x + o
#         #class token分离
#         ct=torch.unsqueeze(x1[:,0,:],dim=1)
#
#         t=x1[:,1:,:]
#
#         #channel attention
#         o2, weights2 = self.attn_chan(self.norm3(t))  ##通道注意力图 weights2 提取
#
#         x2 = t + o2
#         x2 = torch.cat((ct,x2), dim=1)
#         x = x + self.drop_path(x2)
#         x = x + self.drop_path(self.mlp(self.norm2(x)))
#         #
#         if self.training:
#             return x
#         else:
#             # q,k: [B, heads, N, head_dim]
#             # weights2: [B, heads, head_dim, head_dim]
#             q2 = q @ weights2
#             k2 = k @ weights2
#
#             new_weight = (q2 @ k2.transpose(-2, -1)) * s  # s 是 spatial attention 的 scale
#             new_weight = new_weight.softmax(dim=-1)  # [B, heads, N, N]
#             new_weight = new_weight.mean(dim=1, keepdim=True)  # [B, 1, N, N]
#             return x, new_weight
#
#
# class PatchEmbed(nn.Module):
#
#     def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
#         super().__init__()
#         img_size = to_2tuple(img_size)
#         patch_size = to_2tuple(patch_size)
#         num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
#         self.img_size = img_size
#         self.patch_size = patch_size
#         self.num_patches = num_patches
#
#         self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
#
#     def forward(self, x):
#         x = self.proj(x).flatten(2).transpose(1, 2)
#         return x
#
# class PositionEmbeddingSine(nn.Module):
#     def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
#         super().__init__()
#         self.num_pos_feats = num_pos_feats
#         self.temperature = temperature
#         self.normalize = normalize
#         if scale is not None and normalize is False:
#             raise ValueError("normalize should be True if scale is passed")
#         if scale is None:
#             scale = 2 * math.pi
#         self.scale = scale
#
#     def forward(self, x):
#         not_mask = torch.ones((18,18))
#         y_embed = not_mask.cumsum(1, dtype=torch.float32)
#         x_embed = not_mask.cumsum(2, dtype=torch.float32)
#         if self.normalize:
#             eps = 1e-6
#             y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
#             x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
#
#         dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
#         dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)
#
#         pos_x = x_embed[:, :, :, None] / dim_t
#         pos_y = y_embed[:, :, :, None] / dim_t
#         pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
#         pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
#         pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
#         return pos
#
# class VisionTransformer(nn.Module):
#
#     def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
#                  num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
#                  drop_path_rate=0., hybrid_backbone=None, norm_layer=nn.LayerNorm, vis=False):
#         super().__init__()
#         self.num_classes = num_classes
#         self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models
#
#         self.patch_embed = PatchEmbed(
#             img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
#         num_patches = self.patch_embed.num_patches
#
#         self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
#         self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
#         self.pos_drop = nn.Dropout(p=drop_rate)
#
#         dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
#
#         # ##只有空间注意力
#         # self.blocks = nn.ModuleList([
#         #     Block(
#         #         dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
#         #         drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, vis=vis)
#         #     for i in range(depth)])
#
#
#         #空间＋通道注意力
#         self.blocks = nn.ModuleList([
#             # Block(
#             Block2(
#                 dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
#                 drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, vis=vis)
#             for i in range(depth)])
#
#         self.norm = norm_layer(embed_dim)
#
#         # NOTE as per official impl, we could have a pre-logits representation dense layer + tanh here
#         # self.repr = nn.Linear(embed_dim, representation_size)
#         # self.repr_act = nn.Tanh()
#
#         # Classifier head
#         self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()
#
#         trunc_normal_(self.pos_embed, std=.02)
#         trunc_normal_(self.cls_token, std=.02)
#
#     def _init_weights(self, m):
#         if isinstance(m, nn.Linear):
#             trunc_normal_(m.weight, std=.02)
#             if isinstance(m, nn.Linear) and m.bias is not None:
#                 nn.init.constant_(m.bias, 0)
#         elif isinstance(m, nn.LayerNorm):
#             nn.init.constant_(m.bias, 0)
#             nn.init.constant_(m.weight, 1.0)
#
#     def forward_features(self, x):
#         B = x.shape[0]
#         x = self.patch_embed(x)
#
#         cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
#         x = torch.cat((cls_tokens, x), dim=1)
#         x = x + self.pos_embed
#         x = self.pos_drop(x)
#         attn_weights = []
#         if self.training:
#             for blk in self.blocks:
#                 x = blk(x)
#         else :
#
#             for blk in self.blocks:
#                 x, weights = blk(x)
#                 attn_weights.append(weights)
#
#         x = self.norm(x)
#         return x[:, 0], attn_weights
#
#     def forward(self, x):
#         x, attn_weights = self.forward_features(x)
#         x = self.head(x)
#         if self.training:
#             return x
#         else:
#             return x, attn_weights
#
#
# class TSCAM(VisionTransformer):
#     def __init__(self, *args, pretrained_cfg = None,**kwargs):
#         super().__init__(*args, **kwargs)
#         self.head = nn.Conv2d(self.embed_dim, self.num_classes, kernel_size=3, stride=1, padding=1)
#         self.avgpool = nn.AdaptiveAvgPool2d(1)
#         self.sigmoid = nn.Sigmoid()
#         self.head.apply(self._init_weights)
#
#
#         '''###cnn作为骨干
#         self.backbone = ResNet(BasicBlock, [2, 2, 2, 2])
#         self.proj = nn.Conv2d(256, self.embed_dim, kernel_size=3, stride=1)
#         self.pos = nn.Parameter(torch.zeros(1, 677, self.embed_dim))
#         ###'''
#
#     def forward_features(self, x):
#         # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
#         # with slight modifications to return patch embedding outputs
#         B = x.shape[0]
#         x = self.patch_embed(x)## 直接分块塞入
#         # x = self.backbone(x)## cnn作为骨干1
#         # pro_x = self.proj(x).flatten(2).transpose(1, 2)## cnn作为骨干2
#
#         cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
#
#         x = torch.cat((cls_tokens, x), dim=1)
#         x = x + self.pos_embed
#         # x = torch.cat((cls_tokens, pro_x), dim=1)
#         # x = x + self.pos
#
#         x = self.pos_drop(x)
#         attn_weights = []
#         if self.training:
#             for blk in self.blocks:
#                 x = blk(x)
#         else :
#             for blk in self.blocks:
#                 x, weights = blk(x)
#                 attn_weights.append(weights)
#
#         x = self.norm(x)
#         # x[:,1:]=x[:,1:]+pro_x
#         return x[:, 0], x[:, 1:], attn_weights
#
#     def forward(self, x, return_cam=False):
#         x_cls, x_patch, attn_weights = self.forward_features(x)
#         n, p, c = x_patch.shape
#         x_patch = torch.reshape(x_patch, [n, int(p  ** 0.5), int(p ** 0.5), c])
#         x_patch = x_patch.permute([0, 3, 1, 2])
#         x_patch = x_patch.contiguous()
#         x_patch = self.head(x_patch)
#         x_logits = self.avgpool(x_patch)
#         # x_logits = self.sigmoid(x_logits.squeeze(3).squeeze(2))
#         x_logits = x_logits.squeeze(3).squeeze(2)
#
#         if self.training:
#             return x_logits
#         else:
#             attn_weights = torch.stack(attn_weights)  # 12 * B * H * N * N
#             attn_weights = torch.mean(attn_weights, dim=2)  # 12 * B * N * N
#
#             feature_map = x_patch.detach().clone()  # B * C * 14 * 14
#             n, c, h, w = feature_map.shape
#             # cams = attn_weights.mean(0).mean(1)[:, 1:].reshape([n, h, w]).unsqueeze(1)
#             # cams = attn_weights[:-1].sum(0)[:, 0, 1:].reshape([n, h, w]).unsqueeze(1)
#             # cams = attn_weights.sum(0)[:][:, 1:, 1:].sum(1).reshape([n, h, w]).unsqueeze(1)
#             cam = attn_weights.sum(0)[:, 0, 1:].reshape([n, h, w]).unsqueeze(1)
#             cams = cam * feature_map  #cam是新的独立的块                         # B * C * 14 * 14
#             # cams = feature_map   ##取出PSAM块
#
#             return x_logits, nn.ReLU()(cams)
#             # return x_logits, feature_map,cam,nn.ReLU()(cams)
#             # return x_logits, nn.ReLU()(cam)
#             # return x_logits,nn.ReLU()(feature_map)

 ##没有psam块
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)
        out = self.relu(out)

        return out

# -------------------------
# Spatial Attention
# -------------------------

class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., vis=False):
        super().__init__()
        self.vis = vis
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv=self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        # weights = attn if self.vis else None
        weights = attn
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        s = self.scale
        return x, weights, q, k, s
        # return x, weights


# -------------------------
# Channel Attention (head_dim 上的注意力矩阵)
# -------------------------
class Attention_chan(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., vis=False):
        super().__init__()
        self.vis = vis
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights

        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        weights2 = attn.transpose(-2, -1)
        attn = self.attn_drop(attn)

        x = (v @ attn.transpose(-2, -1)).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, weights2



# -------------------------
# Channel Attention (head_dim 上的注意力矩阵)
# -------------------------
##用的这段代码
class Attention_chan2(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0., vis=False):
        super().__init__()
        self.vis = vis
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights

        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        # x: [B, N, C]
        B, N, C = x.shape

        # 正确的 qkv 拆分：按 C 维拆 head（保证 C % num_heads == 0）
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # [B, heads, N, head_dim]

        # 通道注意力：在 head_dim 上做注意力 -> [B, heads, head_dim, head_dim]
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        weights2 = attn  # 保留给 Block2 的 eval 分支用
        attn = self.attn_drop(attn)

        # 回写到 token 表示
        x = (v @ attn.transpose(-2, -1)).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x, weights2


# class Block_spacha(nn.Module):
class Block(nn.Module):

    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0., attn_drop=0.,
                 drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, vis=False):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop,
            vis=vis)
        # NOTE: drop path for stochastic depth, we shall see if this is better than dropout here
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.attn_chan = Attention_chan(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                                        attn_drop=attn_drop, proj_drop=drop, vis=vis)

    def forward(self, x):
        o, weights,q,k,s= self.attn(self.norm1(x))
        x1 = x + o

        # class token分离
        ct = torch.unsqueeze(x1[:, 0, :], dim=1)
        t = x1[:, 1:, :]
        # channel attention
        # o2, weights2 = self.attn_chan(self.norm3(t))
        # x2 = t + o2
        # x2 = torch.cat((ct, x2), dim=1)

        o2, weights2 = self.attn_chan(self.norm3(x1))
        x2 = x1 + o2
        x = x + self.drop_path(x2)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        #
        if self.training:
            return x
        else :
            q = q @ weights2
            k = k @ weights2
            new_weight = (q @ k.transpose(-2, -1)) * s
            new_weight = new_weight.softmax(dim=-1)

            # return x, new_weight
            return x, weights

# -------------------------
# Block2: 空间权重
# -------------------------
class Block2(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None,
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU,
                 norm_layer=nn.LayerNorm, vis=False):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, vis=vis
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        # 通道注意力（你当前用的是 Attention_chan2）
        self.attn_chan = Attention_chan2(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
            attn_drop=attn_drop, proj_drop=drop, vis=vis
        )

    def forward(self, x):
        # 1) 空间注意力（纯空间权重 weights）
        o, weights, q, k, s = self.attn(self.norm1(x))
        x1 = x + o

        # 2) 通道注意力（用于更新 token 特征，但不用于 CAM 权重输出）
        ct = torch.unsqueeze(x1[:, 0, :], dim=1)   # cls
        t  = x1[:, 1:, :]                         # tokens

        o2, weights2 = self.attn_chan(self.norm3(t))
        x2 = t + o2
        x2 = torch.cat((ct, x2), dim=1)

        # 3) 残差 + MLP
        x = x + self.drop_path(x2)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        # 训练时保持原逻辑：只返回 x
        if self.training:
            return x

        # ✅ 关键：推理时返回“纯空间注意力 weights”，给 TSCAM 做 CAM
        # weights shape: [B, heads, N, N]，TSCAM 后面 stack 再 mean(dim=2) 正好兼容
        return x, weights



class PatchEmbed(nn.Module):

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        num_patches = (img_size[1] // patch_size[1]) * (img_size[0] // patch_size[0])
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = num_patches

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x

class PositionEmbeddingSine(nn.Module):
    def __init__(self, num_pos_feats=64, temperature=10000, normalize=False, scale=None):
        super().__init__()
        self.num_pos_feats = num_pos_feats
        self.temperature = temperature
        self.normalize = normalize
        if scale is not None and normalize is False:
            raise ValueError("normalize should be True if scale is passed")
        if scale is None:
            scale = 2 * math.pi
        self.scale = scale

    def forward(self, x):
        not_mask = torch.ones((18,18))
        y_embed = not_mask.cumsum(1, dtype=torch.float32)
        x_embed = not_mask.cumsum(2, dtype=torch.float32)
        if self.normalize:
            eps = 1e-6
            y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
            x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale

        dim_t = torch.arange(self.num_pos_feats, dtype=torch.float32, device=x.device)
        dim_t = self.temperature ** (2 * (dim_t // 2) / self.num_pos_feats)

        pos_x = x_embed[:, :, :, None] / dim_t
        pos_y = y_embed[:, :, :, None] / dim_t
        pos_x = torch.stack((pos_x[:, :, :, 0::2].sin(), pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos_y = torch.stack((pos_y[:, :, :, 0::2].sin(), pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        return pos

class VisionTransformer(nn.Module):

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop_rate=0., attn_drop_rate=0.,
                 drop_path_rate=0., hybrid_backbone=None, norm_layer=nn.LayerNorm, vis=False):
        super().__init__()
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim  # num_features for consistency with other models

        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule

        # ##只有空间注意力
        # self.blocks = nn.ModuleList([
        #     Block(
        #         dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
        #         drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, vis=vis)
        #     for i in range(depth)])


        #空间＋通道注意力
        self.blocks = nn.ModuleList([
            # Block(
            Block2(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, vis=vis)
            for i in range(depth)])

        self.norm = norm_layer(embed_dim)

        # NOTE as per official impl, we could have a pre-logits representation dense layer + tanh here
        # self.repr = nn.Linear(embed_dim, representation_size)
        # self.repr_act = nn.Tanh()

        # Classifier head
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)
        attn_weights = []
        if self.training:
            for blk in self.blocks:
                x = blk(x)
        else :

            for blk in self.blocks:
                x, weights = blk(x)
                attn_weights.append(weights)

        x = self.norm(x)
        return x[:, 0], attn_weights

    def forward(self, x):
        x, attn_weights = self.forward_features(x)
        x = self.head(x)
        if self.training:
            return x
        else:
            return x, attn_weights


class TSCAM(VisionTransformer):
    def __init__(self, *args, pretrained_cfg = None,**kwargs):
        super().__init__(*args, **kwargs)
        self.head = nn.Conv2d(self.embed_dim, self.num_classes, kernel_size=3, stride=1, padding=1)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.sigmoid = nn.Sigmoid()
        self.head.apply(self._init_weights)


        '''###cnn作为骨干
        self.backbone = ResNet(BasicBlock, [2, 2, 2, 2])
        self.proj = nn.Conv2d(256, self.embed_dim, kernel_size=3, stride=1)
        self.pos = nn.Parameter(torch.zeros(1, 677, self.embed_dim))
        ###'''

    def forward_features(self, x):
        # taken from https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/vision_transformer.py
        # with slight modifications to return patch embedding outputs
        B = x.shape[0]
        x = self.patch_embed(x)## 直接分块塞入
        # x = self.backbone(x)## cnn作为骨干1
        # pro_x = self.proj(x).flatten(2).transpose(1, 2)## cnn作为骨干2

        cls_tokens = self.cls_token.expand(B, -1, -1)  # stole cls_tokens impl from Phil Wang, thanks

        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        # x = torch.cat((cls_tokens, pro_x), dim=1)
        # x = x + self.pos

        x = self.pos_drop(x)
        attn_weights = []
        if self.training:
            for blk in self.blocks:
                x = blk(x)
        else :
            for blk in self.blocks:
                x, weights = blk(x)
                attn_weights.append(weights)

        x = self.norm(x)
        # x[:,1:]=x[:,1:]+pro_x
        return x[:, 0], x[:, 1:], attn_weights

    def forward(self, x, return_cam=False):
        x_cls, x_patch, attn_weights = self.forward_features(x)
        n, p, c = x_patch.shape
        x_patch = torch.reshape(x_patch, [n, int(p  ** 0.5), int(p ** 0.5), c])
        x_patch = x_patch.permute([0, 3, 1, 2])
        x_patch = x_patch.contiguous()
        x_patch = self.head(x_patch)
        x_logits = self.avgpool(x_patch)
        # x_logits = self.sigmoid(x_logits.squeeze(3).squeeze(2))
        x_logits = x_logits.squeeze(3).squeeze(2)

        if self.training:
            return x_logits
        else:
            attn_weights = torch.stack(attn_weights)  # 12 * B * H * N * N
            attn_weights = torch.mean(attn_weights, dim=2)  # 12 * B * N * N

            feature_map = x_patch.detach().clone()  # B * C * 14 * 14
            n, c, h, w = feature_map.shape
            # cams = attn_weights.mean(0).mean(1)[:, 1:].reshape([n, h, w]).unsqueeze(1)
            # cams = attn_weights[:-1].sum(0)[:, 0, 1:].reshape([n, h, w]).unsqueeze(1)
            # cams = attn_weights.sum(0)[:][:, 1:, 1:].sum(1).reshape([n, h, w]).unsqueeze(1)
            cam = attn_weights.sum(0)[:, 0, 1:].reshape([n, h, w]).unsqueeze(1)
            cams = cam * feature_map  #cam是新的独立的块                         # B * C * 14 * 14
            # cams = feature_map   ##取出PSAM块

            return x_logits, nn.ReLU()(cams)
            # return x_logits, feature_map,cam,nn.ReLU()(cams)
            # return x_logits, nn.ReLU()(cam)
            # return x_logits,nn.ReLU()(feature_map)



@register_model
def deit_tscam_tiny_patch16_224(pretrained=False, **kwargs):
    model = TSCAM(
        patch_size=16, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    model.default_cfg = _cfg()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth",
            map_location="cpu", check_hash=True
        )['model']
        model_dict = model.state_dict()

        for k in ['head.weight', 'head.bias', 'head_dist.weight', 'head_dist.bias']:
            if k in checkpoint and checkpoint[k].shape != model_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint[k]

        pretrained_dict = {k: v for k, v in checkpoint.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
    return model

@register_model
def deit_tscam_small_patch16_224(pretrained=False, **kwargs):
    model = TSCAM(
        patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    model.default_cfg = _cfg()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth",
            map_location="cpu", check_hash=True
        )['model']
        model_dict = model.state_dict()
        for k in ['head.weight', 'head.bias', 'head_dist.weight', 'head_dist.bias']:
            if k in checkpoint and checkpoint[k].shape != model_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint[k]
        pretrained_dict = {k: v for k, v in checkpoint.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
    return model


@register_model
def deit_tscam_base_patch16_224(pretrained=False, **kwargs):
    model = TSCAM(
        patch_size=22, embed_dim=512, depth=8, num_heads=8, mlp_ratio=4, qkv_bias=True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    model.default_cfg = _cfg()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth",
            map_location="cpu", check_hash=True
        )['model']
        model_dict = model.state_dict()
        for k in ['head.weight', 'head.bias', 'head_dist.weight', 'head_dist.bias']:
            if k in checkpoint and checkpoint[k].shape != model_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint[k]
        pretrained_dict = {k: v for k, v in checkpoint.items() if k in model_dict}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
    return model





