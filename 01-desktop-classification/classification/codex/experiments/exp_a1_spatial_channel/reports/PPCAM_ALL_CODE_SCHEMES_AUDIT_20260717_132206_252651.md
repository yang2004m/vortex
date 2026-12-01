# PPCAM 源码全部方案与注释谱系审计

- 审计时间：2026-07-17 13:22:06（Asia/Singapore）
- 项目根目录：`D:\Study\classification`
- 审计性质：只读源码、注释、入口、日志、既有 manifest 与 checkpoint 元数据审计
- 人工确认：用户明确说明 `TS-CAM/lib/models/deit.py:71` 的“小论文”就是当前 PPCAM 论文；本报告据此把该段视为**作者明确指向论文的完整 PPCAM 源码候选**，而非普通文件名线索
- 未执行：训练、模型构造、forward、定位评价、源码修改、取消注释、checkpoint 写入、Git 提交

## 一、结论先行

### 1. 计数口径

本报告以“会改变分类计算图、残差拓扑或分类头”的差异划分完整训练模型；tiny/small/base、输入尺寸、patch size 等工厂几何差异作为同一结构家族的配置变体，不重复计为新 T 编号。仅改变 `eval` 返回、attention 聚合或最终 map 乘法的差异归入 L 编号，不重复计为训练模型。

按此口径，项目中可还原出 **5 种真正不同的完整训练模型家族（T1–T5）**：

1. **T1：标准纯空间 ViT + CLS 线性分类头**；
2. **T2：纯空间 TS-CAM + patch 卷积分类头 + GAP**；
3. **T3：旧 `Block + Attention_chan`，CLS 参与通道分支的 P2 候选**；
4. **T4：`Block2 + Attention_chan2`，仅 patch token 进入通道分支的 P2/PPCAM**；
5. **T5：EXP-A1 的 Channel-disabled Block2，即保留 Block2 第二残差拓扑、移除通道分支的独立实验模型**。

其中 T3 的类和完整上下游组件都在源码中，但当前工厂没有活动地选中它；它是“源码完整、接线被注释”的历史候选。T1、T2、T4 与 T5 当前均有可调用实现；T3 不能在不改源码的情况下由 `1225最新的train.py` 直接选择。

按最终定位图的**主组成语义**，共有 **5 类（L1–L5）**：SAF only、SA only、SA×SAF、PSA only、PSA×SAF。除此之外还发现：

- 4 种 layer/query 聚合写法，其中 1 种活动、3 种注释；
- 旧 `Block` 中一条基于转置通道矩阵的 `new_weight` 重构候选；
- ReLU、调试 tuple 等返回形式差异。

这些是五类主方案的**实现子变体**，不是五个新的训练模型。若按每一条具体 attention 聚合/重构公式计数，定位实现不止 5 条；本报告在第六节全部列出，不以“5 类”掩盖这些差异。

### 2. 核心判断

- `VIT/1225最新的train.py` 默认且唯一活动调用的是 **T4 的 440×440 灰度变体**：`deit_p2_base_patch16_224 → p2 → p2Former → Block2×8 → Attention_chan2 → Conv2d head → GAP → logits`。
- 当前活动 `VIT/models/Deit.py` 的分类模型是 T4，但其活动定位返回是 **L1 SAF only**。
- 经用户人工确认，`TS-CAM/lib/models/deit.py` 前半段“p2模型 小论文代码”明确指当前 PPCAM 论文。逐行计算表明，该段与当前 T4 的分类训练路径相同，且最终活动于该历史段内部的定位赋值是 `cams = cam * feature_map`；其中 `cam` 来自 `Block2` 重构的 PSA，所以最终返回 **L5 PSA×SAF**。它是现存项目中最强的论文完整 PPCAM 源码候选，而非普通历史 P2 候选。
- `TS-CAM/lib/models/deit.py` 后半段“没有psam块”仍然训练 `Block2 + Attention_chan2`；“没有 PSAM”只表示 eval 返回原始 SA，而不是训练时删除通道注意力。
- 在作者注释身份和数学路径两方面，最符合论文完整 PPCAM 描述的是该注释段所表达的 **T4 分类模型 + L5 PSA×SAF**，不是当前活动的 T4+L1。仍缺运行时源码哈希/checkpoint/日志闭环，故“论文指称实现”不等于“已证明是生成论文数值的确切运行文件”。
- EXP-A1 A1 对应 T4 的分类路径；EXP-A1 A0 对应 T5。A0 不是标准 ViT Spatial-only。
- `p2_440_22/model_best.pth` 最可能属于 T4 的 440 灰度变体，但 T3/T4 的 state_dict 键名和 shape 可以相同，且旧运行没有冻结源码哈希，故不能仅凭 152 keys 证明其运行时一定是 T4，更不能证明它就是论文 87.36% checkpoint。

## 二、全项目候选实现清单

### 2.1 核心实现文件

| 完整路径 | SHA256 | 活动/注释状态 | 工厂、主类与关键范围 | 训练脚本导入 | 运行证据判断 |
|---|---|---|---|---|---|
| `D:\Study\classification\VIT\models\Deit.py` | `92D595DD3D5B4193273A5462A481CC795D13C6E0567FD76EA4310A227E8C14DE` | 当前活动；另含若干注释切换 | `TSCAM` 19–68；`Attention_chan` 157–184；`Attention_chan2` 188–220；`Block` 224–268；`Block2` 271–317；`p2Former` 368–451；`p2` 454–527；P2 工厂 596–635 | 被 `VIT/models/__init__.py` 和 `1225最新的train.py` 导入 | T4 有高置信旧运行证据及 EXP-A1 直接证据；T2 有历史 checkpoint/log；T3 仅代码候选 |
| `D:\Study\classification\VIT\models\VIT.py` | `8A2933E5631CAEDA69FA6B1DAFDAB00F26D11BDE91172467B8E92EC6F68159B3` | 活动 | `Attention` 101–129；纯空间 `Block` 132–150；`VisionTransformer` 211–294；工厂 307–439 | 被 `Deit.py` 的 TSCAM 基类引用；不是 1225 P2 的主干 | `VIT/result/调整前/VIT` 有直接 checkpoint/log 证据 |
| `D:\Study\classification\TS-CAM\lib\models\deit.py` | `B54B2EB2D159636A9FA98DC8BA0F38E505F7895D8CB7CD8072201F0FF864FE44` | 前半论文 PPCAM 完整实现候选整段注释；后半“没有psam块”活动 | 论文指称 PPCAM 71–541；活动 `Attention_chan2` 672–704、`Block` 708–752、`Block2` 757–803、`VisionTransformer` 855–936、`TSCAM` 941–1014、工厂 1018–1081 | 经 `TS-CAM/lib/__init__.py` 注册，`TS-CAM/train.py` 用 timm registry 调用后半活动版本 | 注释身份由用户确认且公式完整匹配 PPCAM；活动无 PSAM 变体有 checkpoint。仍无证据证明论文数值由该注释段的某次运行产生 |
| `D:\Study\classification\TS-CAM\models_vit_tscam_和vis相关.py` | `5D2DE49925D65D725C06952BA7469FBB28A7C8A1DA2BD67D9AA84A60A7D9A57C` | 前 247 行标准 TS-CAM 注释；248–704 完整 P2 活动 | `Attention_chan2` 365–397；`Block` 401–445；`Block2` 448–494；P2 `VisionTransformer` 545–628；`TSCAM` 631–704 | 被 `TS-CAM/eval_loc.py`、`vis.py` 导入；未见训练入口导入 | 有 checkpoint 路径和定位脚本关联；不是训练源码闭环 |
| `D:\Study\classification\可以使用到论文里的结果\models_vit_tscam_和vis相关.py` | `6ECF9DCA016AEA3B981EC8457D83C22779CFE3B8A8EABB75386AFC8031816A0C` | 前部纯 ViT 活动但后续同名类覆盖；完整 P2 段活动 | 纯 ViT 20–193；完整 P2 248–704，关键范围同上一文件 | 被同目录 `loc_tscam.py` 导入；未见训练入口导入 | 目录名不是运行证明；有定位脚本和 checkpoint 路径，高置信为定位副本 |
| `D:\Study\classification\TS-CAM\亮度测试代码\models_vit_tscam_和vis相关.py` | `CDC5257B6BD667CB61586B914410D7803296F834C2AE29BBC299CA51B54FD6B4` | 标准 TS-CAM 20–246 活动；P2 248–704 整段注释 | 纯空间 `Block` 95–116；`VisionTransformer` 119–193；`TSCAM` 196–246 | 被 `生成npy文件.py` 导入；未见训练入口导入 | 有定位/亮度处理脚本，非 P2 训练证据 |
| `D:\Study\classification\BackgroundCAM\lib\models\deit.py` | `C10B4AA0EB507A6DBBDEF37B6220B658EB13A96FD72057D65EEC7650095997D2` | 标准 TSCAM 活动；P2 核心 69–449 注释；后部另一个 TSCAM 活动 | `TSCAM` 18–67、452–526；注释 `Block2` 269–315、注释 P2 主干 366–449 | 属于 BackgroundCAM 子项目 | 只能证明备份了 P2 代码；BackgroundCAM checkpoint 不能作为 P2 运行证据 |
| `D:\Study\classification\codex\experiments\exp_a1_spatial_channel\code\model_ablation.py` | `3A59F7209B017279A9DCD0AADF049D72CC59C3240A779CDF2313660C881E3ED2` | 独立实验活动代码；不改 VIT 原文件 | 导入工厂 50–55；`ClassificationBlock2` 58–89；`P2ClassificationAblation` 92–149；canonical 配对 188–220 | EXP-A1 独立入口调用 | A0/A1 均有完整 manifest、100 epoch 日志和 checkpoint，属于直接运行证据 |

### 2.2 入口与导入文件

| 文件 | SHA256 | 作用 |
|---|---|---|
| `D:\Study\classification\VIT\1225最新的train.py` | `346A9A729EAF749B8CCD7537024746162F487C74D14889FABAF53D56576EFE7B` | 当前 P2 训练入口；唯一活动模型创建语句位于 215 行 |
| `D:\Study\classification\VIT\train_vit.py` | `CE5F52FA71CE518E897C81D8C7778F2309D44B3D9ADFFCE30A9D7FE937FA737C` | 历史 VIT/TSCAM/P2 训练入口；当前活动语句是 P2，VIT/timm 创建行被注释 |
| `D:\Study\classification\VIT\models\__init__.py` | `FCFE769BEA3615DB6D7FFF0DE5E905EFECD3889222D28E29EBC1CF54FA7D71EB` | 导出 TSCAM 三工厂和 P2 工厂 |
| `D:\Study\classification\TS-CAM\train.py` | `31B5804242EBCF4923AB36D837CE6690C39F4DEDC85F51997CC62FE60726F3F5` | 默认 `deit_tscam_base_patch16_224`；经 timm registry 调用 TS-CAM 子项目活动实现 |
| `D:\Study\classification\TS-CAM\lib\models\__init__.py` | `B66FD336BD3C5983BFD49131244C2B6B1CEB37AD491B9543E8F6437AE3E70DAD` | 注册 TS-CAM 子项目工厂 |
| `D:\Study\classification\TS-CAM\eval_loc.py` | `68E84EB96E24E5C54EE0B21782E6103382AA8719045E79F4EEA2235C4680A176` | 导入完整 P2 定位副本，但指向 `_tscam` checkpoint；`strict=False` |
| `D:\Study\classification\TS-CAM\vis.py` | `C082A3F124B4ED630FDC94BD0FE5AB3B8C5504EC3BBD4AE44C66C4EC8BC9FC88` | 导入完整 P2 定位副本，指向 `_p2` checkpoint；`strict=False` |
| `D:\Study\classification\可以使用到论文里的结果\loc_tscam.py` | `F8B3611E1B0DA7B3CDEFD0DCD0171148B7457BA6A09F78004DFD63ED6EE0701F` | 导入同目录完整 P2 副本，指向 `_p2` checkpoint；`strict=False` |
| `D:\Study\classification\TS-CAM\亮度测试代码\生成npy文件.py` | `1ED26DEC75449B6EA07A9B2E03DA7DE388331AF2D7A170177C60A1489FE187B8` | 导入纯空间 TSCAM 副本；`strict=False` |

`tokenMasking.py`、CATR、BackgroundCAM 主体和 Claude inventory 脚本虽命中 “TSCAM/PPCAM” 字符串，但计算图属于其他方法或仅做清单处理，不纳入 PPCAM/P2 的 T 编号。

## 三、训练模型谱系树

```text
PPCAM/P2 源码谱系（按分类计算图）
├── T1 标准纯空间 ViT
│   ├── VIT.py::Attention + Block
│   ├── CLS token -> Linear head
│   └── 历史 VIT checkpoint/log
├── T2 纯空间 TS-CAM
│   ├── 继承 T1 的纯空间 Block
│   ├── patch feature -> Conv2d head -> GAP
│   └── SA × SAF 定位
├── T3 旧 P2 Block 候选
│   ├── Deit.py::Block + Attention_chan
│   ├── CLS 与 patch 一起进入通道分支
│   ├── 旧转置型 new_weight 候选
│   └── 当前未由工厂活动接线
├── T4 当前 P2/PPCAM Block2
│   ├── Deit.py::Block2 + Attention_chan2
│   ├── 仅 patch token 进入通道分支
│   ├── Conv2d head -> GAP
│   ├── 当前活动 eval：L1 SAF only
│   ├── 论文指称完整 PPCAM eval：L5 PSA × SAF
│   └── “没有psam块” eval：L3 SA × SAF
└── T5 EXP-A1 Channel-disabled Block2
    ├── 保留 T4 的第二残差拓扑
    ├── 删除 norm3 + Attention_chan2
    └── 不是标准 ViT Block
```

## 四、五套完整训练模型

### T1：标准纯空间 ViT + CLS 线性头

1. **位置**：`VIT/models/VIT.py`，`Attention` 101–129，`Block` 132–150，`VisionTransformer` 211–294，工厂 307–439。
2. **活动状态**：代码活动；不是 1225 P2 的主模型。`Deit.TSCAM` 继承它。
3. **中文注释含义**：标准 ViT/patch 或 hybrid CNN 输入支持；不是 PPCAM 定义。
4. **工厂/主类**：`vit_*` → `VisionTransformer`。
5. **Block/通道模块**：纯空间 `Block`；没有 `Attention_chan/2`、没有 `norm3`。
6. **CLS 与残差**：CLS 和 patch 共同参与空间自注意力；标准 `x=x+SA(norm1(x))`，再 `x=x+MLP(norm2(x))`。
7. **MLP/final norm/分类头**：MLP、final LayerNorm；CLS token 进入 Linear head。
8. **训练路径**：patch embed → cls/position → 空间 Block×depth → final norm → CLS → Linear logits。
9. **反向传播差异**：与 T2–T5 的分类头或残差拓扑均不同。
10. **1225 直接调用**：否。
11. **运行证据**：`VIT/result/调整前/VIT/model_best.pth` 与 100 epoch `trainlog.txt`，证据等级 1；但旧日志没有源码哈希。
12. **归类**：正式历史 baseline。

### T2：纯空间 TS-CAM + Conv/GAP

1. **位置**：`VIT/models/Deit.py` 19–68；主干来自 `VIT/models/VIT.py` 101–294；工厂 530–594。亮度副本活动范围 20–246。
2. **活动状态**：VIT 模块中活动、可注册；1225 没调用。
3. **工厂/主类**：`deit_tscam_tiny/small/base_patch16_224` → `TSCAM(VisionTransformer)`。
4. **Block/通道模块**：纯空间 `VIT.py::Block`；无通道模块，CLS 不存在通道分支问题。
5. **空间路径/残差**：标准 ViT 空间注意力与标准两段残差。
6. **MLP/final norm/分类头**：final norm 后保留 patch token；`Conv2d(embed_dim,num_classes,3,padding=1)` → GAP → logits。
7. **训练路径**：patch embed → 纯空间 Blocks → patch features → conv class maps（SAF）→ GAP logits。
8. **反向传播差异**：与 T1 相比，主要变化是分类头从 CLS Linear 改为 patch Conv/GAP；不能把 T1→T2 解释成仅“定位返回”变化。
9. **1225 直接调用**：虽然工厂被导出，但脚本没有切换参数；否。
10. **运行证据**：`VIT/result/调整前/TSCAM` 与 TS-CAM `_tscam` checkpoint，证据等级 1/2；确切运行源码未冻结。
11. **归类**：正式历史 TS-CAM baseline。

### T3：旧 `Block + Attention_chan`、CLS 参与通道分支的 P2 候选

1. **位置**：`VIT/models/Deit.py` 的 `Attention_chan` 157–184、`Block` 224–268；`p2Former` 中 387–392 是被注释的 `Block` 接线，P2 工厂可提供完整外壳。
2. **活动状态**：类本身活动，但工厂主干当前选 `Block2`；该完整方案的接线被注释。
3. **中文注释**：387 行写“只有空间注意力”，但计算路径并非纯空间；`Block` 在 239、254 行明确创建并调用通道注意力。该注释技术上不准确。
4. **工厂/主类**：候选接线为 `deit_p2_base_patch16_224 → p2 → p2Former → Block`。
5. **Block/通道模块**：`Block` + `Attention_chan`。
6. **空间路径**：`o,weights,q,k,s=Attention(norm1(x))`；`x1=x+o`。
7. **通道路径与 CLS**：活动代码把整个 `x1`（含 CLS）送入 `Attention_chan(norm3(x1))`。patch-only 三行只是注释。
8. **残差拓扑**：`x2=x1+o2`；随后 `x=original_x+drop_path(x2)`；再 MLP 残差。它不是标准 ViT 残差。
9. **MLP/final norm/分类头**：若接到 `p2`，使用 p2 final norm、Conv2d head 与 GAP。
10. **训练反向传播**：CLS 和 patch 的通道注意力均参与梯度，和 T4 明显不同。
11. **1225 直接调用**：否；需要修改源码接线，当前禁止。
12. **运行证据**：只有代码；T3 与 T4 可拥有相同 state_dict key/shape，现有 checkpoint 不能仅凭 schema 区分。证据等级 4。
13. **归类**：历史候选/调试分支，不可称正式论文模型。

### T4：当前 `Block2 + Attention_chan2` P2/PPCAM

1. **位置**：`VIT/models/Deit.py` 的 `Attention` 123–154、`Attention_chan2` 188–220、`Block2` 271–317、`p2Former` 368–451、`p2` 454–527、工厂 616–635。
2. **活动状态**：当前活动 P2；1225 默认方案。
3. **中文注释**：395 行“空间＋通道注意力”与计算一致；187 行“用的这段代码”指 `Attention_chan2` 是当前选用模块。
4. **工厂/主类**：`deit_p2_base_patch16_224 → p2 → p2Former`。
5. **Block/通道模块**：`Block2` + `Attention_chan2`。
6. **空间路径**：`Attention(norm1(x))` 产生空间输出、原始 weights、q/k/scale；`x1=x+o`。
7. **通道路径与 CLS**：CLS 在 294–296 行拆出并旁路；只有 patch token 经过 `norm3 → Attention_chan2`。
8. **残差拓扑**：patch 先 `t+o2`，再与原 CLS 拼接；`x=original_x+drop_path(x2)`，再 MLP 残差。仍不是标准 ViT 拓扑。
9. **MLP/final norm/分类头**：MLP、final norm；p2 覆盖父类 Linear head，使用 Conv2d(512,2,3,padding=1)+GAP。
10. **训练路径**：440 灰度 → patch22 → 20×20 patch/401 tokens → 8×Block2 → final norm → patch class feature maps → GAP logits。
11. **进入分类反向传播的差异**：`norm3`、`Attention_chan2.qkv/proj`、patch channel residual 全部参与；eval 的 q2/k2/new_weight 不参与训练分支。
12. **1225 直接调用**：是，且没有参数化结构开关。
13. **配置变体**：当前 440/1ch/patch22/512/8/8；注释旧工厂是 224/3ch/patch16/768/12/12；TS-CAM 无 PSAM 工厂是 224/3ch/patch22/512/8/8；它们同属 T4 计算图但权重几何不兼容。
14. **运行证据**：EXP-A1 A1 为等级 1；`p2_440_22` 为结构与日志高置信关联（等级 2）；其他 12 层 P2 checkpoint 至少为结构兼容（等级 2/3）。
15. **归类**：当前正式活动候选；论文身份尚未闭环。

### T5：Channel-disabled Block2（Spatial-only under the Block2 topology）

1. **位置**：`codex/experiments/exp_a1_spatial_channel/code/model_ablation.py`，`ClassificationBlock2` 58–89，完整模型 92–149。
2. **活动状态**：独立实验实现；不修改 `Deit.py`。
3. **工厂/主类**：先由 `deit_p2_base_patch16_224` 创建 canonical T4，再包装成 `P2ClassificationAblation`。
4. **Block/通道模块**：不保留 `norm3` 和 `Attention_chan2`；104 keys、25,683,458 参数。
5. **空间路径**：复用 T4 的 `Attention(norm1(x))`。
6. **CLS 与残差**：`x1=x+spatial_output`；无通道时 `x2=x1`；仍执行 `x=original_x+drop_path(x2)`，故不是 T1 的标准纯空间 Block。
7. **MLP/final norm/分类头**：与 T4 相同。
8. **训练反向传播差异**：相对 T4 只删除通道专属 `norm3` 和 `attn_chan` 48 keys；共同 104 tensors 的 canonical 初始化 bitwise 一致。
9. **1225 直接调用**：否；由 EXP-A1 独立入口调用。
10. **运行证据**：EXP-A1 A0 已完成，具备直接运行证据（等级 1）。
11. **归类**：正式诊断性消融实现，不是旧论文历史版本。

## 五、训练模型总表

| 编号 | 训练方案 | 活动/注释 | Block | 通道模块 | 分类路径关键差异 | 1225调用 | 运行证据 |
|---|---|---|---|---|---|---|---|
| T1 | 标准纯空间 ViT | 活动 baseline | `VIT.py::Block` | 无 | CLS Linear head，标准残差 | 否 | 等级1：历史 VIT log/checkpoint |
| T2 | 纯空间 TS-CAM | 活动工厂 | `VIT.py::Block` | 无 | patch Conv/GAP，标准残差 | 否 | 等级1/2：TSCAM log/checkpoint |
| T3 | CLS 参与通道的旧 P2 | 类活动、主干接线注释 | `Deit.py::Block` | `Attention_chan` | 全 token 通道注意力，双层式残差 | 否 | 等级4：只有代码 |
| T4 | patch-only 通道 P2/PPCAM | 当前活动；完整 PSAM eval 有注释副本 | `Block2` | `Attention_chan2` | patch-only 通道；Conv/GAP | **是** | A1等级1；旧 P2 等级2/3 |
| T5 | Channel-disabled Block2 | EXP-A1 独立活动 | `ClassificationBlock2` | 无 | 保留 Block2 第二残差拓扑 | 否 | 等级1：EXP-A1 A0 |

## 六、定位图方案：与训练模型分离

### 6.1 五类主组成方案

| 编号 | 定位图 | 所属训练模型/checkpoint | 是否重训 | 是否影响分类 Acc | 代码/return 路径 | 当前活动 | 运行证据 |
|---|---|---|---:|---:|---|---|---|
| L1 | **SAF only** | T2/T4 的 Conv class feature map；当前 P2 为 T4 | 否 | 否 | `Deit.py` 515–524，活动 `cams=feature_map` → ReLU return | **当前 P2 活动** | PILOT M0 直接；不是论文原始证据 |
| L2 | **SA only** | T2 可直接返回 raw SA；T4 可在 PSAM 前捕获 raw SA | 否 | 否 | `TSCAM`/`p2` 的 `cam=attn_weights.sum(0)[:,0,1:]`；p2 526 注释可返回 cam | 注释候选/中间量 | PILOT 已保存 raw SA 并用于 M1；尚无独立 SA-only 正式运行 |
| L3 | **SA × SAF** | T2 或 T4 的同一分类 checkpoint | 否 | 否 | `Deit.py::TSCAM` 65–68；TS-CAM 无 PSAM 版 1007–1011 | TSCAM/无PSAM活动 | PILOT M1 直接；历史 TSCAM 有关联 |
| L4 | **PSA only** | 需要 T4 的 channel weights/q/k | 否 | 否 | `Block2` 311–317 产生 `new_weight`；p2 526 注释 return cam | 注释返回/可读中间量 | PILOT M2 直接；非论文原始证据 |
| L5 | **PSA × SAF** | T4 | 否 | 否 | 论文指称 PPCAM 注释段 `TS-CAM/lib/models/deit.py` 529–538；活动副本 697–701 | 论文实现段被整体注释；定位副本活动 | PILOT M3 直接；论文原始运行链仍缺失 |

同一个 T4 checkpoint 可以在不重训的情况下生成 L1–L5；差别发生在 `eval` attention 选择和最终 map 组合。五种 map 绝不能算成五种训练模型。

### 6.2 attention 聚合的四种写法

`VIT/models/Deit.py` 62–65、517–520 以及多个副本保留了下列写法：

1. `attn_weights.mean(0).mean(1)[:,1:]`：先跨层平均，再跨 query token 平均；注释；
2. `attn_weights[:-1].sum(0)[:,0,1:]`：排除最后一层后求和，取 CLS→patch；注释；
3. `attn_weights.sum(0)[:,:,1:,1:].sum(1)`：patch→patch 子矩阵再聚合；注释；
4. `attn_weights.sum(0)[:,0,1:]`：所有层求和后取 CLS→patch；当前活动。

四者即使都称 SA/PSA，也不数学等价。当前可确认的 L2–L5 主定义使用第 4 种。前三种只有注释代码，未找到能将其闭环到论文表格的原始运行记录。

### 6.3 旧 `Block` 的转置型重构候选

T3 的 `Attention_chan` 返回 `weights2=attn.transpose(-2,-1)`；其 `Block` 262–267 用 `q=q@weights2`、`k=k@weights2` 计算 `new_weight`，但活动 return 是 raw `weights`，`return new_weight` 被注释。T4 的 `Attention_chan2` 返回未转置的 `attn`，且 `Block2` 用 patch-only 通道矩阵构造 q2/k2。

因此源码中存在一个与 T4 PSA 不同的“旧全 token、转置矩阵 PSA-like”候选。它是 L4/L5 的历史实现子变体，不应与论文 PSA 自动视为同一公式；也没有直接运行证据。

### 6.4 所有候选 `TSCAM/p2.forward` 的最终生效 map 复核

本表以**最后实际执行的 `cams = ...` 和 return**为准。仅当该 `cam` 最终被使用时，才根据上游 Block 返回判断它是 SA 或 PSA。

| 文件与主类 | 上游 attention | 最终生效赋值/return | 实际最终定位图 | 状态与说明 |
|---|---|---|---|---|
| `VIT/models/Deit.py:19–68`，`TSCAM` | `VIT.py::Block` 返回 raw spatial weights | 65 `cams = ...CLS→patch SA`；66 `cams = cams * feature_map`；68 return | **SA×SAF** | 活动标准 TSCAM |
| `VIT/models/Deit.py:454–527`，`p2` | `Block2` 返回 q2/k2 重构 PSA，520 形成 `cam` | 521 的乘法被注释；522 活动 `cams = feature_map`；524 return ReLU(cams) | **SAF only** | **当前活动 P2 的最终结果**。PSA 已算出但被最终赋值忽略 |
| `TS-CAM/lib/models/deit.py:71–541`，论文指称 PPCAM 注释段的 `TSCAM` | 注释 `Block2` 返回 q2/k2 重构 PSA | 534 `cam=...`；535 `cams = cam * feature_map`；538 return ReLU(cams) | **PSA×SAF** | **历史论文 PPCAM 方案的最终结果**；整段当前被注释 |
| `TS-CAM/lib/models/deit.py:543–1081`，活动“没有psam块” `TSCAM` | 活动 `Block2:803` 返回 raw spatial weights | 1007 `cam=...SA`；1008 `cams = cam * feature_map`；1011 return | **SA×SAF** | 活动。训练仍有通道分支，只取消 PSA 重构输出 |
| `TS-CAM/models_vit_tscam_和vis相关.py:631–704`，`TSCAM` | `Block2:494` 返回 PSA | 697 `cam=...PSA`；698 `cams = cam * feature_map`；701 return | **PSA×SAF** | 活动定位副本 |
| `可以使用到论文里的结果/models_vit_tscam_和vis相关.py:631–704`，`TSCAM` | `Block2:494` 返回 PSA | 697–701 同上 | **PSA×SAF** | 活动定位副本；目录名不是论文运行证明 |
| `TS-CAM/亮度测试代码/models_vit_tscam_和vis相关.py:196–246`，`TSCAM` | 纯空间 Block 返回 SA | 242 `cams_token`；245 `cams = cams_token * feature_map`；246 return | **SA×SAF** | 活动标准 TSCAM；后半 P2 整段注释 |
| `BackgroundCAM/lib/models/deit.py:18–67`，前一个 `TSCAM` | 纯空间 weights | 64 SA；65 `cams = cams * feature_map`；67 return | **SA×SAF** | 类定义活动，但随后被 452 行同名类覆盖，最终工厂不再引用此类名 |
| `BackgroundCAM/lib/models/deit.py:452–526`，后一个 `TSCAM` | 纯空间 weights，518 形成 `cam` | 519 乘法被注释；520 活动 `cams = feature_map`；522 return ReLU(cams) | **SAF only** | 模块加载完成后的有效 `TSCAM` 名称；529–592 工厂实例化这一后定义类 |

结论边界：现存候选中没有一个活动的原始 `TSCAM/p2.forward` 最终直接返回 **SA only** 或 **PSA only**；这两类只存在于注释 return、raw 中间量或独立 PILOT 适配器。不能因为 `Block2` 返回 PSA 就把当前 `p2.forward` 称为 PSA：当前活动最终覆盖为 SAF。

## 七、关键模块逐行比较

### 7.1 Block 级比较

| 步骤 | T1 `VIT.py::Block` | T3 `Deit.py::Block` | T4 当前/历史完整 `Block2` | TS-CAM“没有psam” `Block2` | 判定 |
|---|---|---|---|---|---|
| norm1 + SA | `Attention(norm1(x))` | 同类 SA，额外返回 q/k/s | 与 T3 相同 | 与 T4 相同 | T3/T4/noPSAM 完全相同；T1 返回接口不同但 SA 主公式同类 |
| 第一次残差 | `x=x+drop_path(o)` | `x1=x+o` | `x1=x+o` | 同 T4 | T3/T4相同；与T1训练数学不同，尤其 drop_path 位置 |
| CLS 拆分 | 无单独通道阶段 | 虽拆分，但活动通道调用使用整个 `x1` | CLS 旁路，patch 进入通道 | 同 T4 | T3 与 T4 会改变分类训练 |
| norm3 | 无 | 全 token `norm3` | patch-only `norm3` | patch-only `norm3` | T1不同；T3/T4输入不同 |
| 通道 Attention | 无 | `Attention_chan` | `Attention_chan2` | `Attention_chan2` | T3/T4模块返回方向不同 |
| 第二残差 | 无 | `x2=x1+o2`; `x=original+x2` | patch `t+o2`，CLS旁路，再 `original+x2` | 同 T4 | T3/T4对patch形式相近，但通道输入及CLS路径不同 |
| norm2 + MLP | 标准第二残差 | `x=x+MLP(norm2(x))` | 同 T3 | 同 T4 | 写法相同，输入状态不同 |
| train return | `x,weights` | `x` | `x` | `x` | T4 完整/无PSAM训练完全相同 |
| eval return | raw weights | 活动 raw weights；旧 new_weight 注释 | q2/k2 `new_weight` | raw weights | 只影响定位返回，不改变训练分支 |

### 7.2 `Attention_chan` 与 `Attention_chan2`

两者共同执行：

```text
attn = softmax((q^T @ k) * scale)
token_output = v @ attn^T
token_output -> proj -> dropout
```

在相同输入和相同参数下，二者用于更新 token 的输出数学相同。差异是：

- `Attention_chan` 返回 `weights2=attn^T`；
- `Attention_chan2` 返回 `weights2=attn`。

该差异不改变模块本身的训练输出，但会改变 eval 中 `q/k @ weights2` 的方向。更重要的是，实际 `Block` 把全 token 输入 `Attention_chan`，而 `Block2` 只把 patch token 输入 `Attention_chan2`，所以完整 T3/T4 **分类训练不等价**。

### 7.3 当前 Block2 与论文指称完整 PPCAM Block2

`VIT/models/Deit.py` 271–317 与 `TS-CAM/lib/models/deit.py` 注释 285–331 的训练分支逐行同构：同一 norm1、SA、CLS/patch 拆分、patch-only norm3/Attention_chan2、第二残差、MLP 和 `if self.training:return x`。

差异只在上层 eval map 选择：

- 论文指称完整 PPCAM：Block2 返回 PSA，上层 `TSCAM` 的最终活动赋值执行 `cams=cam*feature_map`，即 `PSA×SAF`；
- 当前 P2：Block2 仍返回 PSA，但 p2 最终忽略 `cam`，活动 `cams=feature_map`；
- “没有psam块”：训练 Block2 相同，eval 的 Block2 直接返回 raw SA，随后 `SA×SAF`。

结论：**论文指称完整 PPCAM Block2 与当前 P2 在 `training=True` 时数学等价；PSAM 重构与最终乘法不进入分类反向传播。** 二者真正的最终定位差异由上层 `cams` 活动赋值确定：论文段为 PSA×SAF，当前 P2 为 SAF only。

### 7.4 其他 Block2 副本

- `TS-CAM/models_vit_tscam_和vis相关.py` 448–494 与“可以使用到论文里的结果”同范围：完整 q2/k2/new_weight，分类 Block2 同 T4；
- `TS-CAM/亮度测试代码/...` 的 248–704 P2 段整体注释，活动的是 T2；
- `BackgroundCAM/lib/models/deit.py` 69–449 P2 段整体注释，不能用 BackgroundCAM 的运行结果证明 P2；
- `TS-CAM/lib/models/deit.py` 活动无 PSAM Block2 只把 eval return 改成 raw weights，训练路径仍是 T4。

## 八、1225 最新训练脚本完整调用链

```text
VIT/1225最新的train.py:20
  from models import deit_p2_base_patch16_224
    -> VIT/models/__init__.py:5
      -> VIT/models/Deit.py:616-635 factory
        -> p2:454-527
          -> p2Former:368-451
            -> Block2 × 8:271-317
              -> Attention:123-154
              -> Attention_chan2:188-220
          -> final norm
          -> Conv2d class head
          -> GAP
          -> logits
  -> weighted CrossEntropyLoss:218-221
  -> AdamW + CosineAnnealingLR:223-226
  -> best validation accuracy gate:247-259
  -> model_best.pth
```

逐项回答：

1. **默认 T 编号**：T4。
2. **其他创建语句**：1225 脚本没有另一个活动模型创建语句，也没有参数化的模型选择；历史 `train_vit.py` 有被注释的 timm/VIT 创建语句。
3. **Block 类型**：`Block2`，不是 `Block`。
4. **通道分支**：启用，且参与分类反向传播。
5. **通道模块**：`Attention_chan2`。
6. **PSAM 是否参与训练反向传播**：若 PSAM 指 q2/k2 重构后的 PSA，则否；它位于 `eval` 分支。若泛指通道注意力分支，则该分支会参与训练，必须避免术语混用。
7. **PSAM 是否只在 eval 生成**：是，`new_weight` 只在 `self.training == False` 时构造。
8. **是否能通过参数切换方案**：不能；没有 CLI/model enum。切换 Block、TSCAM 或返回方式需要改源码或使用独立包装。
9. **tiny/small/base**：脚本调用名字为 `deit_p2_base_patch16_224`，但活动工厂实际是 512维、8层、8头、patch22、440灰度，不是标准 DeiT-Base 768/12/12。
10. **`p2_440_22` 最可能方案**：T4 的 440 灰度变体，证据为入口路径、checkpoint 152 keys/全部 shape、8层通道/norm3 键和日志配置；但旧运行源码未冻结，T3/T4 schema 又可相同，故属于高置信推测，不是直接源码证明。

训练脚本数据与保存链的直接代码证据还包括：数据根 `Aurora-tscam调整后`（26行），440灰度 transform（54–74），ImageFolder train/val（181–192），batch 8、train `drop_last=True`（197–211），`pretrained=False`（215），class-weight CE（218–221），best checkpoint（247–259）。

## 九、中文注释解释表

| 注释位置 | 注释原意 | 对应代码范围 | 归类 | 能否证明运行过 |
|---|---|---|---|---|
| `TS-CAM/lib/models/deit.py:71` “p2模型 小论文代码 1.空间+通道 2.通道调控空间” | 用户确认“小论文”就是当前 PPCAM 论文；代码含空间+通道分类特征更新、通道调控 q/k 得到 PSA、最终 PSA×SAF | 注释 72–541 | **论文指称的完整 PPCAM 实现候选** | 能证明作者将该方案对应到论文；不能单独证明某 checkpoint/表格由它运行产生 |
| `TS-CAM/lib/models/deit.py:543` “没有psam块” | 后半版本不输出 q2/k2 重构的 PSA，而输出 raw SA | 活动 544–1081 | 历史/活动切换 | 有对应 checkpoint 高置信；不等于训练无通道 |
| `VIT/models/Deit.py:187` “用的这段代码” | 当前选择 `Attention_chan2` | 188–220 | 当前活动 | 由 T4 state schema/EXP-A1 直接支持 |
| `VIT/models/Deit.py:387` “只有空间注意力” | 注释意图是切到 `Block` | 387–392 | 候选，但注释错误 | 否；`Block` 实际含通道 |
| `VIT/models/Deit.py:395` “空间＋通道注意力” | 当前主干选 `Block2` | 395–401 | 当前活动 | 是，EXP-A1 A1 直接；旧 P2 高置信 |
| `VIT/models/Deit.py:463` “cnn作为骨干” | 尝试以 ResNet/BasicBlock 特征替代直接 patch embed | 463–482 | 未完成候选/调试 | 否；`ResNet` 在该文件无完整定义和活动接线 |
| `VIT/models/Deit.py:521–527` 多种 cams/return | 尝试 SAF、PSA、乘法、调试 tuple 等不同定位返回 | 515–527 | eval 候选 | PILOT 对四类有独立实现证据；不能证明这些注释原先跑过 |
| `TS-CAM`/`BackgroundCAM` 多处 TSCAM 注释 | 保存标准 TS-CAM 或在 P2 与 TS-CAM 之间切换 | 各文件 18–68 或 20–246 | baseline/历史副本 | 部分有 checkpoint；具体副本身份未冻结 |
| `VIT/models/Deit.py:596–615` 旧 P2 工厂 | 标准 224 RGB、patch16、768/12/12 P2 配置及可选 DeiT 预训练 | 596–615 | 历史配置 | 有结构兼容 checkpoint；不能证明 pretrained 实际使用 |
| `VIT/models/Deit.py:622–634` pretrained 分支 | 若传 `pretrained=True`，从官方 DeiT URL 选择形状兼容权重 | 622–634 | 活动但本次调用未走 | 1225 明确传 False；旧 checkpoint 自身不能证明初始化历史 |
| `BasicBlock`/CNN 注释 | CNN/hybrid backbone 尝试 | Deit 90–120、463–482 | 不完整候选 | 无 |
| `PositionEmbeddingSine` | 正弦位置编码候选 | Deit 337–366；副本相应范围 | 未接线候选 | 无；活动模型使用可学习 `pos_embed` |

## 十、checkpoint、日志与运行证据

证据等级：1=直接运行证据；2=高置信关联；3=仅结构兼容；4=只有代码、无运行证据。

| 对象 | SHA256 / schema | 可支持的判断 | 证据等级与限制 |
|---|---|---|---|
| EXP-A1 A1 best | `1A8F5EB8C392146620FCF4C82BA3FBB31326DE3C64C39113EADE7533BA59DEEE`；152 keys；8层 attn_chan/norm3；440/1ch/22/512 | 明确 T4 分类路径 | 等级1，manifest/source hash/config 完整 |
| EXP-A1 A0 | 104 keys；无 48 个通道专属 keys | 明确 T5 | 等级1 |
| `VIT/result/p2_440_22/model_best.pth` | `F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5`；152 keys；shape 与 A1 全同 | 440 灰度通道 Block 结构族；最可能 T4 | 等级2；源码未冻结，不能区分 T3/T4 行为，也不对应论文87.36闭环 |
| `VIT/result/调整前/p2/model_best.pth` | `BA9C896DEA5174E10CD8875CAA2DF0F4BFF98111664F9BC55DD6DA58EE2C1171`；224 keys；12层通道/norm3；RGB/16/768 | 旧 12 层 P2 结构族 | 等级2/3；不能证明完整 PSAM eval |
| `VIT/result/调整前/TSCAM/model_best.pth` | `7C81FD6D034036A6CC690F97993B2E5057DD58D1CD5EDFA0904F807C9606BEBB`；152 keys；无通道/norm3 | T2 标准空间 TS-CAM | 等级1/2 |
| TS-CAM `_p2` checkpoint | `874AF56BF3EE21E42227CA1728757A55B24EF57490BA09864D052CFC38983BA1`；224 keys | 12层 RGB P2 同族 | 等级2/3 |
| TS-CAM `_tscam` checkpoint | `668E8DD5C8EF5F7FA47E74858BA697FAE54C2AC7642C24675C192302104E9E5A`；152 keys；无通道 | T2 | 等级2 |
| TS-CAM “没有psam” checkpoint | `FF1758BDA9F7C9E9CEE3D9953B16A2E1EA2EE8895F6F21A6ABA513599362E0D4`；152 keys；8层通道/norm3；224 RGB/22/512 | T4 分类拓扑、L3 eval 的高置信候选 | 等级2；没有源码哈希闭环 |

`VIT/result/调整前/VIT`、`TSCAM`、`p2` 与 `p2_440_22` 均有完整 100 epoch 文本日志；它们能证明相应路径曾被训练，但日志只记录入口路径、数据计数和指标，没有保存运行时源码哈希。checkpoint key/shape 可以判断结构族，不能判断 `eval` return，也不能区分无参数行为差异。

既有 PILOT-39 输出对 L1、L3、L4、L5 给出了直接“公式确实执行过”的证据；它是 39 张 legacy subset 的诊断运行，不是论文 Table I/II 原始证据。SA-only 仅作为 raw SA 中间量被保存并用于 L3，尚未作为独立 L2 最终评价运行。

## 十一、未计为独立完整训练模型的代码

1. `p2Former` 自带 CLS Linear head，但活动工厂实例化其子类 `p2`，后者覆盖 head 和 forward；没有独立工厂闭环，因此不另设 T 编号。
2. `BasicBlock`、CNN backbone、`PositionEmbeddingSine` 都是未接线候选；CNN 段还依赖未在该文件完成定义的 `ResNet`，不构成可直接调用的完整方案。
3. T4 的 440/22/512/8、224/16/768/12、224/22/512/8 是几何配置变体，不是新的通道/残差计算图；但 checkpoint 彼此通常不兼容。
4. tiny/small/base 是 T2 的规模变体；1225 实际没有在三者间选择。
5. SAF/SA/PSA 的不同 return 和乘法不改变训练 logits，不设 T 编号。
6. `Block` 与 `Block2` 不能作为“纯空间 vs 空间+通道”的公平单变量对照，因为 CLS 通道参与、通道矩阵方向和残差行为同时变化。

## 十二、十二项最终回答

1. **共有多少种真正不同的完整训练模型？** 按分类计算图/残差拓扑计为 **5 种 T 家族**。其中 T3 是完整但断开接线的历史候选；若只数当前无需改源码即可调用的实现，则为 T1、T2、T4、T5 四种。
2. **共有多少种定位图生成方案？** 主组成语义为 **5 类 L 方案**。另有 3 条非活动 attention 聚合公式、1 条活动聚合公式和一个旧转置型 PSA-like 重构子变体；具体代码路径多于五条。
3. **哪些只是同一训练模型的不同 eval 返回？** T4 的 SAF only、SA only、SA×SAF、PSA only、PSA×SAF，以及“完整 PSAM/没有 PSAM/当前 SAF-only”三个文件版本，分类训练路径相同或同族，主要差在 eval。
4. **1225 最新脚本默认使用哪套？** T4，440×440 灰度、patch22、embed512、8层、8头、Block2+Attention_chan2、Conv/GAP。
5. **当前活动 P2 是哪套？** T4+L1：分类用 T4，活动最终 map 是 SAF only。
6. **历史完整 PPCAM 是哪套？** 分类仍为 T4；定位最终为 L5 PSA×SAF。核心注释段位于 `TS-CAM/lib/models/deit.py:71–541`。用户已确认其“小论文”指 PPCAM 论文，因此它应称为论文指称实现，而非普通历史 P2 候选。
7. **哪套最符合论文完整 PPCAM？** **该论文指称注释段表达的 T4+L5**。作者注释身份和公式/计算路径同时支持这一结论；但缺少运行时源码哈希、论文 checkpoint 和原始日志，尚不能证明现存文件字节就是生成论文表格的最终运行版本。
8. **EXP-A1 A0/A1 对应什么？** A0=T5；A1=T4 的分类等价包装。A0 不等于 T1，也不等于 `Deit.py::Block`。
9. **`p2_440_22` 最可能是哪套？** 最可能是 T4 的 440 灰度变体；证据等级 2。不能排除当时源码行为与当前不同，不能证明论文 checkpoint。
10. **是否遗漏重要训练方案？** 此次补充确认了此前容易被忽略的 T3（CLS 参与通道的旧 Block）和 T5（Block2 拓扑下禁用通道）；同时确认“没有psam块”不是新的无通道训练模型。CNN/正弦位置编码仅是不完整候选。
11. **最小渐进式消融链建议？** 训练轴只做 `T5 Channel-disabled Block2 → T4 Spatial+Channel Block2`；定位轴固定同一个 T4 checkpoint，依次核验 `SA only → PSA only → PSA×SAF`，同时保留 `SAF only` 与 `SA×SAF` 作为必要锚点。更严谨地说，定位部分是一个 2×2 关系：SA↔PSA 检验 PSAM，分别与 SAF 相乘检验融合，SAF-only 是独立基线。不要使用 T3 `Block` 与 T4 `Block2` 作为单变量消融。
12. **哪些歧义必须人工提供历史信息？** 论文最终源码/commit 或哈希；论文最终 checkpoint；旧运行当时选 `Block` 还是 `Block2`；“PSAM”在作者笔记中究竟指通道分支还是 q2/k2 重构；论文使用哪条 attention 聚合公式；旧 checkpoint 是否使用 pretrained；论文 Table I/II 的原始日志、数据清单和评价输出。

## 十三、审计边界

- “代码存在”只证明方案曾写入项目；未据此声称正式训练或写入论文。
- “可以使用到论文里的结果”等目录名仍只作为线索；但 `TS-CAM/lib/models/deit.py:71` 的“小论文”身份已有用户人工确认，故可用于确定作者意图，不能替代运行 provenance。
- “state_dict 结构兼容”没有被表述为“就是论文 checkpoint”。
- 本报告没有执行模型构造或 forward，checkpoint 判断来自既有只读元数据审计和 manifest。
- 本报告没有准备或运行 EXP-B1、EXP-C1，也没有提出超出最小渐进链的新实验。
