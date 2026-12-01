import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import DropPath, trunc_normal_

# -------------------------- 1. Patch Embedding (图像转Token) --------------------------
class PatchEmbed(nn.Module):
    """图像分Patch并映射为Token，DeiT标准结构"""
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=384):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2

        # 卷积等价于Patch线性投影
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        # (B, 3, 224, 224) -> (B, embed_dim, 14, 14) -> (B, 196, embed_dim)
        x = self.proj(x).flatten(2).transpose(1, 2)
        return x

# -------------------------- 2. 标准MLP模块 --------------------------
class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class BatchWiseTokenSelector(nn.Module):
    def __init__(self, select_ratio=0.05):
        super().__init__()
        self.select_ratio = select_ratio  # 论文固定选取 5% Token (k=5%)

    def forward(self, attn_maps):
        """
        输入：前3层Transformer的平均注意力图
        :param attn_maps: (B, N, N) 类Token与Patch Token的注意力图，N=14(224/16)
        :return: mask_map (B, N, N) 掩码图：0=被掩码的判别Token，1=保留Token
        """
        B, H, W = attn_maps.shape
        # 步骤1：展平整个Batch的注意力值，全局选Top-k
        flat_attn = attn_maps.reshape(-1)  # (B*H*W,)
        total_tokens = flat_attn.shape[0]
        topk_num = int(total_tokens * self.select_ratio)

        # 步骤2：获取全局Top-k判别Token的索引
        _, topk_idx = torch.topk(flat_attn, k=topk_num)
        # 步骤3：初始化掩码图（默认全1：保留所有Token）
        mask_map = torch.ones_like(flat_attn)
        mask_map[topk_idx] = 0  # 判别Token置0（被掩码）
        mask_map = mask_map.reshape(B, H, W)  # (B, N, N)

        return mask_map
class MaskGuidedAttention(nn.Module):
    """MGA: Mask Guided Self-Attention 掩码引导自注意力"""
    def __init__(self, dim, num_heads=6, qkv_bias=True, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5  # 缩放系数 √C

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask_map):
        """
        :param x: Token序列 (B, seq_len, dim)，seq_len=197(196Patch+1Class)
        :param mask_map: 空间掩码图 (B, 14,14)
        :return: 注意力输出 x
        """
        B, seq_len, dim = x.shape
        N = int(math.sqrt(seq_len - 1))  # N=14 (Patch维度)

        # 1. 拼接Class Token掩码（Class Token永久保留，mask=1）论文公式(6)
        patch_mask = mask_map.flatten(1)  # (B, 196)
        cls_mask = torch.ones(B, 1, device=x.device, dtype=x.dtype)
        full_mask = torch.cat([cls_mask, patch_mask], dim=1)  # (B, 197)
        mask_mat = full_mask.unsqueeze(1).repeat(1, seq_len, 1)  # (B,197,197)

        # 2. 生成注意力权重矩阵 W = QK^T / √C 论文公式(5)
        qkv = self.qkv(x).reshape(B, seq_len, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)  # (B, heads, seq_len, head_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # (B, heads, seq_len, seq_len)

        # 3. 应用掩码规则 论文公式(7)(8)
        # i==j: 自身Token保留；i≠j: 受mask控制
        diag_mask = torch.eye(seq_len, device=x.device).unsqueeze(0).unsqueeze(0)  # 单位矩阵
        final_mask = diag_mask + (1 - diag_mask) * mask_mat.unsqueeze(1)
        attn = attn.masked_fill(final_mask == 0, -1e9)

        # 4. Softmax + 注意力加权求和
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, seq_len, dim)

        # 5. 输出投影
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
class TMTBlock(nn.Module):
    """Token Masking Transformer Block (TMTB)"""
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True,
                 drop=0., attn_drop=0., drop_path=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = MaskGuidedAttention(dim, num_heads, qkv_bias, attn_drop, drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x, mask_map):
        # 公式(2)(3): LayerNorm -> MGA -> 残差连接
        x = x + self.drop_path(self.attn(self.norm1(x), mask_map))
        # 公式(4): LayerNorm -> MLP -> 残差连接
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

# 原生Transformer Block（前3层、后6层使用）
class VanillaBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=True,
                 drop=0., attn_drop=0., drop_path=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.MultiheadAttention(dim, num_heads, dropout=attn_drop, batch_first=True)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x), self.norm1(x), self.norm1(x))[0])
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class IntermediateTokenLoss(nn.Module):
    """中间Token激活损失 L_ta 论文公式(10)-(12)"""
    def __init__(self, embed_dim=384, num_classes=200):
        super().__init__()
        self.cls_head = nn.Linear(embed_dim, num_classes)
        self.ce = nn.CrossEntropyLoss()

    def forward(self, all_cls_tokens, label):
        """
        :param all_cls_tokens: 12层Transformer的所有Class Token (12, B, embed_dim)
        :param label: 图像标签 (B,)
        :return: L_ta 损失值
        """
        # 公式(10): 12层Class Token取平均
        avg_cls_token = torch.mean(all_cls_tokens, dim=0)  # (B, embed_dim)
        # 公式(11): MLP分类头
        cls_logit = self.cls_head(avg_cls_token)
        # 公式(12): 交叉熵损失
        loss_ta = self.ce(cls_logit, label)
        return loss_ta

class TMT_TSCAM(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=200,
                 embed_dim=384, depth=12, num_heads=6, mlp_ratio=4., select_ratio=0.05):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.img_size = img_size
        self.N = img_size // patch_size  # 空间维度 N=14

        # 1. Patch Embedding + Class Token + 位置编码
        self.patch_embed = PatchEmbed(img_size, patch_size, in_chans, embed_dim)
        self.num_patches = self.patch_embed.num_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=0.)

        # 2. 批量Token选择器
        self.token_selector = BatchWiseTokenSelector(select_ratio)

        # 3. 构建12层Transformer（论文分层规则）
        dpr = [x.item() for x in torch.linspace(0, 0.1, depth)]  # DropPath概率
        self.blocks = nn.ModuleList()
        # 前3层：原生Block（用于提取注意力图、选择判别Token）
        for i in range(3):
            self.blocks.append(VanillaBlock(embed_dim, num_heads, mlp_ratio, drop_path=dpr[i]))
        # 中间3层(4-6)：TMT Block（掩码Token核心层）
        for i in range(3, 6):
            self.blocks.append(TMTBlock(embed_dim, num_heads, mlp_ratio, drop_path=dpr[i]))
        # 后6层(7-12)：原生Block
        for i in range(6, 12):
            self.blocks.append(VanillaBlock(embed_dim, num_heads, mlp_ratio, drop_path=dpr[i]))

        # 4. TS-CAM 语义感知图分支（WSOL定位核心）
        self.semantic_conv = nn.Conv2d(embed_dim, num_classes, kernel_size=3, padding=1)
        self.gap = nn.AdaptiveAvgPool2d(1)

        # 5. 分类头 & 中间Token损失头
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.cls_head = nn.Linear(embed_dim, num_classes)
        self.token_loss_fn = IntermediateTokenLoss(embed_dim, num_classes)

        # 初始化权重
        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def get_attn_map(self, x_block):
        """提取前3层的平均注意力图（用于Token选择）"""
        B = x_block.shape[0]
        # 提取Class Token与Patch Token的注意力（简化实现，对齐TS-CAM）
        patch_tokens = x_block[:, 1:, :].reshape(B, self.N, self.N, self.embed_dim)
        attn_map = torch.mean(patch_tokens, dim=-1)  # (B,14,14)
        return attn_map

    def forward(self, x, label=None, is_train=True):
        B = x.shape[0]
        # -------------------------- 前置：Token嵌入 --------------------------
        x = self.patch_embed(x)  # (B, 196, 384)
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B,1,384)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, 197, 384)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        all_cls_tokens = []  # 保存12层所有Class Token（用于L_ta）
        mask_map = None

        # -------------------------- 遍历12层Transformer --------------------------
        for idx, blk in enumerate(self.blocks):
            if idx < 3:
                # 前3层：原生Block，提取注意力图 + 选择判别Token
                x = blk(x)
                cur_cls_token = x[:, 0, :]
                all_cls_tokens.append(cur_cls_token)
                # 仅训练阶段生成掩码图
                if is_train and idx == 2:
                    attn_map = self.get_attn_map(x)
                    mask_map = self.token_selector(attn_map)
            elif 3 <= idx < 6:
                # 中间3层：TMT Block（应用Token掩码）
                x = blk(x, mask_map)
                cur_cls_token = x[:, 0, :]
                all_cls_tokens.append(cur_cls_token)
            else:
                # 后6层：原生Block
                x = blk(x)
                cur_cls_token = x[:, 0, :]
                all_cls_tokens.append(cur_cls_token)

        # -------------------------- 分类分支 (L_cls) --------------------------
        x = self.norm(x)
        final_cls_token = x[:, 0, :]
        cls_logit = self.cls_head(final_cls_token)

        # -------------------------- TS-CAM 定位分支（生成定位图） --------------------------
        patch_feat = x[:, 1:, :].reshape(B, self.N, self.N, self.embed_dim).permute(0, 3, 1, 2)
        semantic_map = self.semantic_conv(patch_feat)  # 语义感知图 (B, C, 14,14)
        loc_map = semantic_map  # 最终定位图（推理使用）

        # -------------------------- 损失计算（仅训练阶段） --------------------------
        if is_train and label is not None:
            all_cls_tokens = torch.stack(all_cls_tokens)  # (12, B, 384)
            loss_ta = self.token_loss_fn(all_cls_tokens, label)
            loss_cls = F.cross_entropy(cls_logit, label)
            loss_total = 0.1 * loss_ta + loss_cls  # λ=0.1 论文固定超参
            return cls_logit, loc_map, loss_total

        # 推理阶段：返回分类结果 + 定位图
        return cls_logit, loc_map