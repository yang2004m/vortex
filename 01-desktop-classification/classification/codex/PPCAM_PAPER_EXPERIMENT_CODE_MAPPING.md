# PPCAM 论文实验—代码对应关系

范围：只读核对 `D:\Study\classification` 中当前生效代码和被注释的历史代码。未训练、未推理、未加载 checkpoint，也未修改任何原始文件。

## 结论先览

- 当前 440 灰度 P2 分类训练链是 `VIT/1225最新的train.py` → `VIT/models/Deit.py::deit_p2_base_patch16_224` → `p2` → `p2Former` → `Block2 + Attention_chan2`。它当前 eval 最终返回的是 **SAF only**，不是完整 PPCAM 图。
- 注释“`p2模型 小论文代码 1.空间+通道 2.通道调控空间`”是论文所指的完整 PPCAM 代码：其最终图是 **PSA×SAF**。
- “`没有psam块`”代码没有去除通道注意力；它只把 eval 输出从 PSA 改回原始 SA，最终图是 **SA×SAF**。
- Table II 和 Supplementary Table S1 都是同一 PPCAM 分类 checkpoint 上的定位图组成比较，按论文语义不应额外训练分类模型；但现有 checkpoint 与论文 87.36% 的闭环尚未证明。

## 一、PPCAM 分类训练实验

### 当前活动训练链

| 项目 | 对应代码 |
|---|---|
| 训练脚本 | `D:\Study\classification\VIT\1225最新的train.py:20, 24–45, 173–265` |
| 模型工厂 | `D:\Study\classification\VIT\models\Deit.py:617–635`，`deit_p2_base_patch16_224(pretrained=False, **kwargs)` |
| 主模型类 | `D:\Study\classification\VIT\models\Deit.py:454–527`，`class p2(p2Former)`；父类 `p2Former` 在 `:368–452` |
| Block 装配 | `p2Former.__init__:395–401` 实际装配 `Block2`；`Block2` 在 `:271–317` |
| 通道模块 | `Block2.__init__:282–286` 使用 `norm3 + Attention_chan2`；`Attention_chan2` 在 `:188–220` |
| 分类头 | `p2.__init__:454–460` 的 `Conv2d` 分类头和 `AdaptiveAvgPool2d` |
| 当前是否生效 | 是。`1225最新的train.py:20` 直接 import 工厂，`:215` 实例化它。 |

`Block2` 训练分支为：空间 attention → 将 CLS 与 patch token 分开 → 仅 patch token 经 `Attention_chan2(norm3)` → 拼回 CLS → 残差和 MLP（`Deit.py:288–307`）。因此当前分类训练确实启用了完整通道分支。

### 与 EXP-R1 的关系

静态代码对应为**是**：`D:\Study\classification\Claude\experiments\exp_r1_original_training_reproduction\run_copy.py:20–24` 将项目和 `VIT` 加入 `sys.path` 后，仍执行 `from models import deit_p2_base_patch16_224`；其数据/输出配置在 `:27–48`。因此，若 EXP-R1 是由该 `run_copy.py` 启动，它使用的模型调用链就是上面的当前活动 P2 训练链。

本轮未查看运行进程，所以只确认源码对应关系，不判断 EXP-R1 此刻是否仍在运行。

### 当前 P2 的实际定位图（防止混淆）

虽然 `Block2` 在 eval 计算 `new_weight`（PSA，`Deit.py:309–317`），但 `p2.forward` 当前活动语句是：

```python
# Deit.py:520–524
cam = ...
cams = feature_map
return x_logits, nn.ReLU()(cams)
```

所以当前活动 P2 的最终返回是 **SAF only**。`cams = cam * feature_map` 在 `:521` 是注释状态。

## 二、无 PSAM 实验：SA × SAF

| 问题 | 代码核验结果 |
|---|---|
| 对应代码 | `D:\Study\classification\TS-CAM\lib\models\deit.py:543–1082`，开头注释为“`没有psam块`”；该段当前未被整段注释。 |
| 模型/工厂 | `VisionTransformer:855–940`、`TSCAM:941–1014`；工厂 `deit_tscam_base_patch16_224:1064–1082`。`TS-CAM/train.py:98–419` 的配置将 `MODEL.ARCH` 设为该工厂（`:121–123`）。 |
| Block2 eval 返回 | `Block2:757–803`；训练时仍使用 `norm3 + Attention_chan2`，eval 最后是 `return x, weights`（`:801–803`），其中 `weights` 是原始空间 attention。 |
| 上层 cams | `TSCAM.forward:1007–1011`：`cam = ...` 后执行 `cams = cam * feature_map`，返回 `nn.ReLU()(cams)`。 |
| 结论 | `cam` 来自原始 SA，故最终为 **SA×SAF**。 |
| 是否注释 | 否，当前为活动段。 |
| 是否需要重新训练 | 按论文 Table II 的设计，否；它应与 PSAM on 共用同一个分类 checkpoint，只切换 eval 定位图。 |
| 能否与完整 PPCAM 共用 checkpoint | 理论上可以：两个段的 `Block2` 训练路径都是空间 attention + patch-only `Attention_chan2`。但现有候选 checkpoint 是否与该精确几何、数据和历史源码严格匹配，尚未确认，不能直接把任一候选当作论文共用 checkpoint。 |

注意：“没有psam块”**不等于**没有通道注意力，也不等于 EXP-A1 的 Channel-disabled Block2。

## 三、有 PSAM 实验：完整 PPCAM = PSA × SAF

| 问题 | 代码核验结果 |
|---|---|
| “小论文代码” | `D:\Study\classification\TS-CAM\lib\models\deit.py:71–541`，整段注释；第 71 行写明“`p2模型 小论文代码 1.空间+通道 2.通道调控空间`”。用户已确认“小论文”指当前 PPCAM 论文。 |
| 通道模块 | 注释的 `Attention_chan2:200–232`；它把通道 attention 保存为 `weights2 = attn`（`:222–232`）。 |
| q/k 调制 | 注释的 `Block2:285–331`；eval 在 `:325–330` 做 `q2 = q @ weights2`、`k2 = k @ weights2`，再以 `q2 @ k2.transpose(-2,-1)`、softmax 和 head 平均生成 `new_weight`。 |
| Block2 返回 | 注释 `:331`：`return x, new_weight`；这就是每层重构后的 PSA 来源。 |
| 上层聚合/最终图 | 注释的 `TSCAM.forward:526–538` 先聚合 attention 得 `cam`，再在 `:535` 执行 `cams = cam * feature_map`，`:538` 返回它。 |
| 结论 | `cam` 是 PSA、`feature_map` 是 SAF，因此该表达式是 **PSA×SAF**，即完整 PPCAM。 |
| 是否注释 | 是，`71–541` 整段被注释。 |
| 是否需要重新训练 | 按论文 Table II 设计，否；应与无 PSAM 共用一个分类 checkpoint。 |
| 能否与无 PSAM 共用 checkpoint | 理论上可以，前提是两侧实例化参数和分类训练权重完全一致；当前项目没有证明论文历史 checkpoint 已满足这个严格条件。 |

存在两个未注释的 224/RGB 可执行镜像：

- `D:\Study\classification\TS-CAM\models_vit_tscam_和vis相关.py:300–704`
- `D:\Study\classification\可以使用到论文里的结果\models_vit_tscam_和vis相关.py:300–704`

它们的 `Block2:448–494` 返回 `new_weight`，`TSCAM.forward:698–701` 返回 `cam * feature_map`。这两个镜像可证明该完整路径曾以活动代码保存，但不能单凭目录名或结构兼容证明它们就是论文 87.36% 的运行版本。

## 四、补充材料：组成地图实验

补充材料正式比较的是 **SAF only、PSA only、PSA×SAF**。三者应复用同一 PPCAM 分类 checkpoint，不需要额外分类训练；区别只在最终选择/组合的定位图。

| 正式地图 | 对应语句 | 文件路径与行号 | 当前状态 | 是否需要重新训练 |
|---|---|---|---|---:|
| SAF only | `cams = feature_map`；`return x_logits, nn.ReLU()(cams)` | `D:\Study\classification\VIT\models\Deit.py:515–524` | 当前活动 | 否 |
| SAF only（论文候选 return） | `return x_logits, nn.ReLU()(feature_map)` | `D:\Study\classification\TS-CAM\lib\models\deit.py:541` | 注释 | 否 |
| PSA only | `return x_logits, nn.ReLU()(cam)` | `D:\Study\classification\TS-CAM\lib\models\deit.py:540` | 注释 | 否 |
| PSA × SAF（完整 PPCAM） | `cams = cam * feature_map`；`return x_logits, nn.ReLU()(cams)` | `D:\Study\classification\TS-CAM\lib\models\deit.py:535, 538` | 注释 | 否 |
| PSA × SAF（活动镜像） | `cams = cam * feature_map`；`return x_logits, nn.ReLU()(cams)` | `D:\Study\classification\TS-CAM\models_vit_tscam_和vis相关.py:698, 701` | 当前活动副本 | 否 |

`SA only` 在项目中有历史代码，但论文的该补充表没有把它列为正式比较项；因此不并入本表的正式实验。

## 五、Table I：方法对比实验

| 方法 | 代码是否存在 | 训练入口 | 模型文件 | checkpoint | 能否直接复现 Table I |
|---|---|---|---|---|---|
| CAM | 部分存在 | `D:\Study\classification\train_resnet18.py` | 脚本要求 `models.ResNetCAM.ResNetCAM`（`:13`），当前项目中未确认该实现 | 有候选：`D:\Study\classification\result\aurora_resnet_cam\resnet_cam_resnet18_aurora_20251212_180713_best.pth` | 否；模型源文件未确认，定位脚本也是遗留 Grad-CAM/旧协议 |
| B-CAM | 存在 | `D:\Study\classification\BackgroundCAM\train.py:95–372` | `D:\Study\classification\BackgroundCAM\network.py:21–260`，`WSOLSystem` | 有候选：`D:\Study\classification\BackgroundCAM\ckpt_cls\AuroraBinary\backgroundcam_wsolsystem_resnet50_SEED26_BS32_2025-12-23-22-12\ckpt\model_best.pth` | 否；当前评价不实现论文 150 图多框 P/R/F1 协议 |
| TS-CAM | 存在 | `D:\Study\classification\TS-CAM\train.py:98–419`；另有 `VIT\train_vit.py` 但其活动语句固定 P2 | 标准纯空间模型：`D:\Study\classification\VIT\models\Deit.py:19–68`，backbone `D:\Study\classification\VIT\models\VIT.py:101–294`；无 PSAM 历史模型在 `TS-CAM\lib\models\deit.py` | 有候选：`D:\Study\classification\TS-CAM\ckpt_cls\AuroraBinary\deit_tscam_base_patch16_224_tscam\ckpt\model_best.pth` | 否；需先确认模型—checkpoint 链和论文统一评价协议 |
| CATR | 存在两条链 | 链 A：`D:\Study\classification\CATR\train.py:340–618`；链 B：`D:\Study\classification\VIT\train_CATR.py` | 链 A：`CATR\models.py:24–506`；链 B：`VIT\models\CATR.py:31–233` | 有候选：`D:\Study\classification\CATR\result\model_best.pth`、`D:\Study\classification\VIT\result\CATR\model_best.pth` | 否；两条链的输入/模型配置不一致，不能混用 |
| PPCAM | 存在当前链、注释论文链和活动镜像 | 当前：`VIT\1225最新的train.py`；历史：`TS-CAM\train.py` | 当前：`VIT\models\Deit.py`；完整 PPCAM：`TS-CAM\lib\models\deit.py:71–541` | 候选：`D:\Study\classification\VIT\result\p2_440_22\model_best.pth`；另有 `TS-CAM\ckpt_cls\AuroraBinary\deit_tscam_base_patch16_224_p2\ckpt\model_best.pth` | 否；未证明任一候选是论文 87.36% checkpoint，且论文 150 图评价链未恢复 |

## 六、定位可视化与评价脚本

| 脚本 | 实际导入/地图 | 对应代码 | 脚本是否存在 | 备注 |
|---|---|---|---|---|
| `D:\Study\classification\TS-CAM\vis.py` | PSA×SAF | `vis.py:11, 148–164` 导入 `models_vit_tscam_和vis相关.TSCAM`；该模型在 `:698–701` 返回 `cam*feature_map` | 是 | 可视化脚本；使用遗留 checkpoint 加载链，不能自动视为论文正式结果 |
| `D:\Study\classification\TS-CAM\eval_loc.py` | PSA×SAF | `eval_loc.py:11, 194–216` 导入同一模型并取 `cams[0, pred_cls]` | 是 | 评价脚本存在，但旧 `top_ratio`、IoU=0.1、首 GT/最大连通域等协议不符合论文 |
| `D:\Study\classification\可以使用到论文里的结果\loc_tscam.py` | PSA×SAF | `loc_tscam.py:11, 140–159` 导入其目录内的完整 PPCAM 活动镜像 | 是 | 历史可视化/评价候选；不是论文统一多框协议 |
| `D:\Study\classification\VIT\models\Deit.py` 当前 P2 | SAF only | `p2.forward:520–524` | 模型输出存在 | 未找到与该当前 P2 严格配套、且符合论文协议的专用定位评价脚本；`VIT\eval_loc.py` 实际是 CATR，不是 P2 |
| `D:\Study\classification\eval_loc_resnet.py` | CAM/Grad-CAM | 脚本内 Grad-CAM 路径 | 是 | 旧定位协议，不是论文统一多框评价 |
| `D:\Study\classification\BackgroundCAM\eval_loc.py` | B-CAM 背景/阈值可视化 | `BackgroundCAM\eval_loc.py` | 是 | 存在，但不直接计算论文 Table I 的定位 P/R/F1 |

## 其他历史尝试（不纳入论文正式实验）

- `VIT/models/Deit.py:224–268` 的 `Block` 不是纯空间 Block：它仍使用 `Attention_chan`，CLS 也进入通道分支。因此不能列入论文的 Spatial-only 或 Table II。
- `VIT/models/VIT.py:132–150` 才是真正纯空间 `Block`。它对应标准 TS-CAM backbone，不是上述 P2/Block2 的单变量替换。
- `VIT/models/Deit.py:387–392` 的“只有空间注意力”装配被注释，但连接的是前述含 `Attention_chan` 的 `Block`，不能据注释名称认定为纯空间实验。
- `TS-CAM/亮度测试代码/models_vit_tscam_和vis相关.py:300–704` 是完整 PPCAM 224/RGB 镜像的逐行注释副本，属于亮度测试历史代码，不能证明正式论文实验已运行。

## 使用提醒

这份表只回答“论文实验对应哪段代码”。它不能证明论文 Table I/II/S1 的原始结果已恢复：当前仍缺少可严格闭环的 87.36% PPCAM checkpoint、对应日志/源码版本，以及论文写明的 150 张多框定位集和统一评价器。
