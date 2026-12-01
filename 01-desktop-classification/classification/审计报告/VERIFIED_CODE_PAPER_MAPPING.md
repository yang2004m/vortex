# PPCAM 论文—代码映射核验

## 映射表

| 论文/实验主张 | 当前代码证据 | 结论 |
|---|---|---|
| 主干交替使用空间与通道注意力 | `Deit.py` 的 `Block2` 先 `Attention`，后对 patch tokens 调用 `Attention_chan2` | [代码确认] 一致 |
| cls token 不参与通道注意力 | `Deit.py:293-302` 显式拆分 cls，仅处理 `t=x1[:,1:,:]` | [代码确认] 一致 |
| PSAM 不参与分类训练 | `Block2` 训练分支在 `new_weight` 前返回；CE 只使用 logits | [代码确认] 一致 |
| PSA 来自空间 q/k 经通道权重重构 | eval 分支计算 `q2=q@weights2`、`k2=k@weights2`、`new_weight` | [代码确认] 一致 |
| SAF 是类别语义特征图 | patch features 经 Conv2d(512→2) 后既用于 GAP 分类又作为 `feature_map` | [代码确认] 一致 |
| PPCAM = PSA × SAF | 当前有效代码为 `cams=feature_map`，乘法被注释 | [风险] 不一致 |
| 当前返回可称“完整 PPCAM” | 返回的是 `ReLU(SAF)` | [风险] 不可直接这样命名 |
| 完整 PPCAM Acc=87.36 | 当前候选日志 best val=78.36 | [风险] 无法映射 |
| 完整 PPCAM P/R/F1=76.03/83.46/79.51 | 仓库中仅约束/计划文档出现该组数字 | [需要人工确认] 缺少原始记录 |
| 无 PSAM、PSA only、SAF only 的论文数字 | 未找到 checkpoint 哈希、冻结脚本、命令、逐图框或汇总文件的闭环 | [需要人工确认] 缺少原始记录 |

## 当前实现的规范命名

- [代码确认] `Current SAF-only implementation`：当前 `VIT/models/Deit.py` 的实际返回。
- [代码确认] `PSA×SAF candidate implementation`：可由独立适配层复现的候选组合，但当前主文件未返回。
- [文件名或注释推测] `Paper-defined PPCAM`：论文公式所定义的方法；尚未与某个冻结代码/checkpoint/评价输出建立闭环。

## 历史代码不能替代来源证据

- [代码确认] `TS-CAM/models_vit_tscam_和vis相关.py` 当前副本含 `cam * feature_map`。
- [风险] 该文件修改时间为 2026-03-03，晚于 2025-12-17 的旧定位日志；日志运行时版本不可恢复。
- [代码确认] 旧日志加载链过滤 `head.*`、使用 `strict=False`，并记录 72 unexpected 与 2 missing 参数。
- [风险] 即使目录名为 `vit_p2`，也不能据此把其 P=74.36%、R=100% 视为论文 PSA×SAF 结果或当前 checkpoint 结果。

## checkpoint—模型映射

| checkpoint | 静态结构 | 与当前 P0-1 模型关系 |
|---|---|---|
| `VIT/result/p2_440_22/model_best.pth` | 440/22/1ch/512/8 blocks/Conv head；152 键和 shape 全匹配 | [代码确认] 当前唯一静态严格兼容候选 |
| `VIT/result/调整前/VIT/model_best.pth` | 224/16/3ch/768/12 blocks/Linear head | [风险] 不匹配当前模型，也不是公平 A0 |
| `VIT/result/调整前/p2/model_best.pth` | 224/16/3ch/768/12 blocks/Conv head | [风险] 不匹配当前 P0-1 配置 |
| `TS-CAM/.../deit_tscam_base_patch16_224_p2/...` | 224/16/3ch/768/12 blocks/Conv head | [风险] 历史候选，不能与当前模型混用 |
| `TS-CAM/.../deit_tscam_base_patch16_224_没有psam/...` | 约 220/22/3ch/512/8 blocks；`pos_embed=(1,101,512)` | [风险] 不是当前 440/1ch 模型；目录名不能证明公平“无 PSAM” |

## 最终判断

- [风险] 论文公式与当前主代码不一致。
- [代码确认] 当前候选 checkpoint 的结构可支持同权重 SAF 与 PSA×SAF 诊断。
- [需要人工确认] 在可靠评价入口、完整多框规则和运行时严格加载验证完成前，不能宣称复现论文结果。

