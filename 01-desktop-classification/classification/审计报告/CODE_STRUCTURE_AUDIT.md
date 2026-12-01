# PPCAM 代码结构只读审计

## 审计边界

- [代码确认] 本报告只读取源码、日志、checkpoint 的 ZIP/pickle 元数据、文件哈希和数据文件；未反序列化 checkpoint，未实例化或加载模型，未运行 smoke test、推理或训练。
- [代码确认] 当前分支为 `ppcam-experiment-expansion`；开始写报告前工作区 clean。
- [代码确认] 未修改任何 Python 文件。

## 1. 主实现与工厂

- [代码确认] 当前 PPCAM 候选主实现是 `VIT/models/Deit.py`；`VIT/models/__init__.py:5` 导出 `deit_p2_base_patch16_224`。
- [代码确认] 当前训练入口是 `VIT/1225最新的train.py`；其第 20 行导入工厂，第 215 行以 `pretrained=False, num_classes=2` 构造模型。
- [代码确认] `VIT/models/Deit.py:617-635` 的有效工厂固定构造 `p2(img_size=440, patch_size=22, in_chans=1, embed_dim=512, depth=8, num_heads=8, mlp_ratio=4, qkv_bias=True)`。
- [代码确认] 440/22 产生 20×20=400 个 patch token；加 cls token 后共 401 个 token。

## 2. 真实调用链

```text
VIT/1225最新的train.py:main
  → models.deit_p2_base_patch16_224
  → VIT/models/Deit.py:p2
  → p2Former.__init__
  → Block2 × 8
  → Attention（空间 token 注意力）
  → Attention_chan2（只对 400 个 patch token 做通道注意力）
  → Conv2d(512→2, 3×3) 分类头
  → AdaptiveAvgPool2d(1)
  → 2 类 logits
```

- [代码确认] `p2Former` 的有效 blocks 位于 `Deit.py:395-401`，使用 `Block2`，不是注释中的 `Block`。
- [代码确认] `Block2` 在 `Deit.py:293-303` 分离 cls token，只把 patch token 送入 `Attention_chan2`。
- [代码确认] 训练分支在 `Deit.py:306-307` 直接返回 token；PSAM 的 `q2/k2/new_weight` 仅在 eval 分支 `Deit.py:308-317` 计算。
- [代码确认] PSAM 不进入分类损失，也不参与分类反向传播。

## 3. 关键张量流

| 环节 | 静态形状 | 证据结论 |
|---|---:|---|
| 输入 | `[B,1,440,440]` | [代码确认] 训练 transform 与模型工厂一致 |
| patch tokens | `[B,400,512]` | [代码确认] 20×20 patch grid |
| 加 cls 后 | `[B,401,512]` | [代码确认] `Deit.py:477-480` |
| 空间 q/k | `[B,8,401,64]` | [代码确认] `Attention` |
| 通道权重 `weights2` | `[B,8,64,64]` | [代码确认] `Attention_chan2` |
| PSAM `new_weight` | `[B,1,401,401]` | [代码确认] `Block2` 对 8 heads 求均值 |
| SAF `feature_map` | `[B,2,20,20]` | [代码确认] Conv2d 分类头输出 |
| PSA `cam` | `[B,1,20,20]` | [代码确认] 8 层 PSAM 求和后取 cls→patch |
| logits | `[B,2]` | [代码确认] GAP 后输出 |

## 4. SAF、PSA 与当前返回图

- [代码确认] `Deit.py:504-515` 先用卷积分类头生成每类 `feature_map`，该图同时用于 GAP 分类，因此可作为 SAF。
- [代码确认] `Deit.py:512-520` 将各层 `new_weight` 堆叠、对 singleton head 维求均值、跨层求和并取 cls→patch，生成 PSA `cam`。
- [代码确认] `Deit.py:521` 的融合语句被注释；第 522 行生效的是 `cams = feature_map`。
- [代码确认] `p2.forward()` 当前最终返回 `ReLU(SAF)`，即 **SAF only**；参数 `return_cam` 不控制该分支，真正分支条件是 `self.training`。
- [风险] 注释 `##取出PSAM块` 与实际 `cams = feature_map` 含义相反，不能把注释当作证据。

## 5. 论文公式一致性

- [风险] 论文定义 `PPCAM = PSA ⊙ SAF`，当前有效代码返回 SAF only，二者不一致。
- [文件名或注释推测] `TS-CAM/lib/models/deit.py` 的旧注释块及 `TS-CAM/models_vit_tscam_和vis相关.py:697-701` 存在 `cam * feature_map`，只能证明历史代码曾有候选实现，不能证明论文结果由其生成。
- [需要人工确认] 论文 Table 中旧指标缺少带源码版本、checkpoint 哈希、命令和逐图结果的冻结记录。

## 6. Block、Block2 与纯空间候选

- [代码确认] `VIT/models/Deit.py:224-268` 的 `Block` 同时含 `Attention` 与 `Attention_chan`，不是纯空间 Block。
- [代码确认] `Block` 与 `Block2` 同时改变三项：`Attention_chan`/`Attention_chan2`、cls 是否参与通道注意力、eval 返回原始空间 attention/PSAM `new_weight`。
- [风险] 因此 `Deit.py` 内 `Block vs Block2` 不是公平单变量消融。
- [代码确认] 真正不含通道注意力的候选 `Block` 位于 `VIT/models/VIT.py:132-150`。
- [风险] 旧 `VIT/result/调整前/VIT/model_best.pth` 静态结构为 224/16/3ch/768/12 层、Linear head，并不匹配当前 440/22/1ch/512/8 层、Conv2d head，不能直接充当公平 A0。

## 7. 当前 P0-1 checkpoint 静态兼容性

候选：`VIT/result/p2_440_22/model_best.pth`

- [代码确认] 大小：136,440,785 bytes；SHA256：`F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5`。
- [代码确认] 仅用 `zipfile + pickletools` 静态解析得到 152 个参数键，block 索引为 0—7。
- [代码确认] 按当前工厂和模块定义推导的期望参数也是 152 个；键集合无 missing/extra，全部静态 shape 一致。
- [代码确认] 关键 shape：`pos_embed=(1,401,512)`、`patch_embed.proj.weight=(512,1,22,22)`、`head.weight=(2,512,3,3)`。
- [需要人工确认] 未执行运行时 `model.load_state_dict(..., strict=True)`；因此结论是“静态严格兼容”，不是“已实际加载成功”。

## 8. 旧宽松加载链必须单独解释

- [代码确认] `TS-CAM/eval_loc.py:178-181` 主动删除所有 `head.*`，随后调用 `load_state_dict(..., strict=False)`。
- [代码确认] `a_correct_result/vit_p2_0.03_0.1_2025_12_17/log.txt` 记录 missing 2 项：`head.weight`、`head.bias`。
- [代码确认] 同一日志记录 unexpected 72 项：12 层各 2 个 `norm3` 参数（24 项）及各 4 个 `attn_chan` qkv/proj 参数（48 项）。
- [风险] 这 72 项在该次宽松加载中未进入目标模型；分类头因被过滤而保持目标模型初始化值。CAM 与 logits 都直接依赖该 head，该次结果不能作为论文 PPCAM 复现证据。
- [风险] 该日志是 2025-12-17，而当前 `TS-CAM/eval_loc.py` 修改于 2026-01-06、其导入的模型副本修改于 2026-03-03；当前 Git 对该文件只有 2026-07-16 的初始快照，无法恢复日志运行时源码。
- [文件名或注释推测] 旧日志所在目录名暗示使用了“vit_p2”候选，但日志没有记录 checkpoint 路径或 SHA256，不能把该问题直接归因于当前 `p2_440_22` checkpoint。

## 9. 审计结论

- [代码确认] 当前训练主干为 Spatial+Channel 的 `Block2×8`，PSAM 只在 eval 生成 PSA。
- [代码确认] 当前实际定位图为 SAF only。
- [风险] 当前代码与论文 `PSA×SAF` 公式不一致。
- [代码确认] 当前 P0-1 checkpoint 在参数名与 shape 层面严格匹配当前模型。
- [需要人工确认] 运行时加载成功与数值可用性尚未验证；用户当前未授权该验证。

