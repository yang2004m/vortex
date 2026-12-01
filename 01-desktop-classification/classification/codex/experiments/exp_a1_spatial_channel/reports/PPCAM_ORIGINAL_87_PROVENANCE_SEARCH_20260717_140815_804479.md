# PPCAM 论文 87.36% 原始 checkpoint 与实验来源溯源

- 审计时间：2026-07-17
- 第一阶段范围：`D:\Study\classification`
- 审计方式：只读文件枚举、文本检索、压缩包目录读取、checkpoint 元数据/state_dict 检查、Git 对象检查
- 未执行：模型构造、forward、训练、定位评价、解压、源码或 checkpoint 修改、Git 写操作、D 盘范围扩展

## 一、结论摘要

1. **第一阶段没有找到论文分类准确率 87.36% 对应的原始 checkpoint。** 项目内共检查 85 个 `.pth`；没有 checkpoint 顶层指标或已保存实验指标记录 87.36% 或 `0.8736`。
2. **现存最可信的 440 灰度 P2 候选仍是** `D:\Study\classification\VIT\result\p2_440_22\model_best.pth`，但其内部明确记录 `best_acc=0.7835616438356164`，即 **78.3562%**，不是 87.36%。
3. 该 78.36% checkpoint 与 `VIT\result\p2_440_22\trainlog.txt` 在 epoch、指标、输出路径、配置和类别统计上形成高置信闭环；日志最佳点是第 96 个 one-based epoch，checkpoint 内 `epoch=95`。它不能替代论文 checkpoint。
4. 项目中存在最符合论文公式的源码候选：`TS-CAM\lib\models\deit.py:71–541` 的“p2模型 小论文代码”。该段分类结构为 **T4：Block2 + Attention_chan2**，定位最终为 **PSA×SAF**；但整段当前被注释，且没有运行时源码哈希、87.36 checkpoint 和配套日志闭环。
5. 项目中存在历史 P2 定位日志，但它只评估 39 张图、使用 `top_ratio=0.03`、`IoU=0.1`、单最大连通域，并在加载时缺失分类头且忽略通道参数。该链条不能证明论文 Table I，也不能证明 87.36 checkpoint 使用 PSA×SAF。
6. 87.36% 无法由 603、1095、4380 或 635 个逐样本等权整数计数直接四舍五入得到；它可由 `4783/5475=87.360731%`，或旧训练脚本 `drop_last=True` 时 `3823/4376=87.362888%` 得到。这只是**评价口径线索**，不能据此认定 87.36 是训练集准确率。
7. 若继续第二阶段，建议先扩大到 **`D:\Study`**，不要一开始扫描整个 D 盘；优先查找旧的 `D:\Study\Aurora-tscam`、重复项目目录、IDE 历史导出、压缩备份和外部训练输出。

## 二、证据等级

| 等级 | 定义 |
|---|---|
| 1. 直接闭环 | checkpoint、日志、运行源码、数据配置与结果之间有明确且相互一致的直接标识 |
| 2. 高置信关联 | 多项字段、路径、时间和指标一致，但缺源码哈希或唯一运行 ID |
| 3. 仅结构兼容 | state_dict 键和 shape 可加载于同一结构族，但不能证明实际运行版本 |
| 4. 仅名称/目录线索 | 仅文件名、目录名或注释暗示用途 |
| 5. 已排除 | 内部指标、结构、时间或协议明确不符合 87.36 来源 |

## 三、搜索覆盖与阴性结果

### 3.1 模型文件与压缩包

- `.pth`：85 个。
- `.pt`、`.ckpt`：0 个。
- `.tar`、`.rar`、`.7z`：0 个。
- `.zip`：1 个，`data\Aurora-Vortex-Classification-Dataset.zip`。
- 该 ZIP 含 5482 个 entry、5475 个图像文件，未压缩总大小 313,241,348 bytes；内部没有 checkpoint、Python、日志、CSV、JSON、Office 或 LaTeX 文件。
- 未解压任何压缩包。

85 个 `.pth` 的组成：

| 组 | 数量 | 结论 |
|---|---:|---|
| TS-CAM“没有psam” `model_best + model_epoch1..60` | 61 | 同一 8 层通道结构序列，累计 `best_top1` 最高 60.3653%，排除 |
| EXP-A1 2026 年初始化/A0/A1 产物 | 8 | 有完整新实验 provenance，晚于论文历史材料，排除为原始来源 |
| `result` 下 ResNet/ViT | 6 | 结构或指标不符，排除 |
| VIT 历史/当前结果 | 4 | 包括 P2 74.16% 和 78.36%，均非 87.36% |
| TS-CAM 其他 best | 3 | 最高 74.98%，均非 87.36% |
| BackgroundCAM、CATR | 3 | 模型族或指标不符，排除 |

### 3.2 日志、表格与文档

- 检索了项目内 `.txt`、`.log`、`.csv`、`.json`、`.md`、`.tex`、`.py` 等文本。
- 项目内没有 `.xlsx`、`.xls`、`.docx`、`.tex` 或 `events.out.tfevents.*` 可作为论文原始汇总来源。
- `87.36`、`76.03`、`83.46`、`79.51` 的完整论文数字组合只出现在论文转录、审计或实验规划文档中；没有原始训练日志、逐样本预测、评价输出或 checkpoint 指标支撑。
- 唯一落在原始日志中的 `0.8736` 是 BackgroundCAM 某个 batch 的 loss 移动平均，不是准确率。
- `VIT\result\p2_440_22\trainlog.txt` 含 `78.36%`，不含分类 `87.36%`；其末期训练 accuracy 包括 87.07、87.25、86.97、87.52、86.79、87.61、87.32%，没有 87.36%。
- 根目录 `过去式.csv` 有 635 行历史正类预测，413 行正确，accuracy 为 **65.0394%**；它不是 87.36 来源，也不是完整二分类验证集。

### 3.3 Git 与历史痕迹

- 当前 Git 历史从 2026-07-16 的项目备份开始，晚于 2025-12 的历史训练，不能还原当时运行源码。
- `git stash list` 为空；reflog 只有当前初始化及审计提交链。
- `git fsck --unreachable --no-reflogs --full` 找到的未引用 blob 均为 2026 年审计报告、数据候选清单或现有历史预测副本；没有旧 checkpoint、旧 P2 训练日志或 87.36 原始输出。
- 第一阶段范围内没有 `.history` 或 VS Code Local History 目录。位于用户配置目录的 VS Code 历史不在本阶段搜索范围内。

## 四、checkpoint 候选审计

### 4.1 核心 P2/PPCAM 候选

| 候选 | SHA256 / 大小 / 时间 | 顶层字段与指标 | state_dict 与关键 shape | 结构归属 | 87.36 判断 |
|---|---|---|---|---|---|
| `VIT\result\p2_440_22\model_best.pth` | `F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5`；136,440,785 B；创建 2025-12-25 21:38:34，修改 23:39:40 | `model, epoch, best_acc, cfg, classes, class_weight`；`epoch=95`；`best_acc=0.7835616438356164` | 152 keys；8 层 `attn_chan`、8 层 `norm3`；pos `[1,401,512]`；patch `[512,1,22,22]`；head `[2,512,3,3]` | 最可能 T4 440 灰度变体；T3/T4 仅凭 schema 无法区分 | **排除为 87.36；现存最可信但仅 78.36 的候选** |
| `VIT\result\调整前\p2\model_best.pth` | `BA9C896DEA5174E10CD8875CAA2DF0F4BFF98111664F9BC55DD6DA58EE2C1171`；456,797,569 B；创建 2025-12-25 18:59:56，修改 20:23:13 | `model, epoch, best_acc, cfg, classes`；`epoch=87`；`best_acc=0.7415525114155251` | 224 keys；12 层通道/norm3；pos `[1,197,768]`；RGB patch16；Conv head | T3/T4 的 224-base 结构族，不能由 schema 唯一区分 | 排除，74.16% |
| `TS-CAM\ckpt_cls\AuroraBinary\deit_tscam_base_patch16_224_p2\ckpt\model_best.pth` | `874AF56BF3EE21E42227CA1728757A55B24EF57490BA09864D052CFC38983BA1`；456,797,057 B；创建 2025-12-16 21:35:47，修改 23:01:35 | `epoch, state_dict, best_top1`；`epoch=42`；`best_top1=64.47488584126512` | 224 keys；12 层通道/norm3；pos `[1,197,768]`；RGB patch16；Conv head | 224-base P2 结构族 | 排除，64.47% |
| TS-CAM `...CLS_SEED26...\model_best.pth` | `E2A365079BBAEAEBBE08A2E61133E33AB524AF58CA2094D55BD899E52EA2A229`；456,797,057 B；创建 2025-12-17 12:20:07，修改 13:19:31 | `epoch=39`；`best_top1=74.97716896370666` | 224 keys；12 层通道/norm3；RGB patch16；Conv head | 名称提示 CLS 通道候选，schema 不能证明 T3/T4 行为 | 排除，74.98% |
| TS-CAM `...没有psam\ckpt\model_best.pth` | `FF1758BDA9F7C9E9CEE3D9953B16A2E1EA2EE8895F6F21A6ABA513599362E0D4`；137,808,337 B；创建 2025-12-29 19:09:35，修改 19:17:26 | `epoch=23`；`best_top1=60.36529681062045` | 152 keys；8 层通道/norm3；pos `[1,101,512]`；RGB patch22；Conv head | T4 分类拓扑；“没有psam”只改变 eval attention 返回，不是无通道训练模型 | 排除，60.37% |
| 同目录 `model_epoch1..60.pth` | 60 个；创建/修改范围 2025-12-29 19:09:35–19:30:07；各文件均已计算 SHA256 | 累计 `best_top1` 从 0 到最高 60.36529681062045 | 每个均 152 keys、8 层通道/norm3、相同几何 | 同一 T4/noPSAM 历史 run | 全部排除；没有隐藏的 87.36 epoch |
| EXP-A1 A1 best | `1A8F5EB8C392146620FCF4C82BA3FBB31326DE3C64C39113EADE7533BA59DEEE`；136,437,393 B；创建 2026-07-17 04:26:15 | 新实验 metadata；best epoch 80；validation accuracy 63.5616% | 152 keys；440/1ch/22/512；明确 T4 | T4，直接 provenance | 排除为论文原始来源 |

说明：`model_epoch1..60.pth` 每个文件的 SHA256 均不同；报告按同一运行序列合并列示，因为它们具有相同路径前缀、schema 和累计 best 指标链。全量只读解析已逐文件完成，没有仅抽查文件名。

### 4.2 其他 checkpoint 组

| 对象 | 内部最佳指标 | 排除理由 |
|---|---:|---|
| TS-CAM 标准 `_tscam` | 60.4566% | 无通道/norm3，且指标不符 |
| `VIT\result\调整前\TSCAM` | 59.5434% | T2 纯空间 TS-CAM，指标不符 |
| `VIT\result\调整前\VIT` | 69.7717% | T1 标准 ViT，指标不符 |
| `result\aurora_vit\1216_1600` | 67.3973% | 标准 ViT 线性头，指标不符 |
| BackgroundCAM | 59.5434% | 模型族和指标不符 |
| CATR 两个候选 | 55.5251%、57.9909% | 模型族和指标不符 |
| ResNet/CAM 文件 | checkpoint 未保存 87.36 指标且 state_dict 为 CNN | 不是 PPCAM/P2 |

## 五、78.36% 候选的已确认来源

`p2_440_22` 的闭环如下：

`VIT\1225最新的train.py`
→ `VIT\models\Deit.py::deit_p2_base_patch16_224`
→ `p2 → p2Former → Block2×8 → Attention_chan2`
→ Conv2d 分类头 + GAP
→ `data\Aurora-tscam调整后`
→ train 4380（1922/2458）、val 1095（460/635）
→ `VIT\result\p2_440_22\trainlog.txt`
→ `model_best.pth` 的 `best_acc=0.7835616438356164`

证据等级为 **2（高置信关联）**，而非等级 1，原因是 2025 年运行没有保存源码 SHA256 或唯一 run manifest；但 checkpoint 内配置、epoch、最佳指标、类别、权重、输出路径与日志完全一致。

该 checkpoint 的分类结构最可能是 T4，但 state_dict 的 152 keys 和 shape 本身不能区分 T3 与 T4 的 token 处理行为。它更不能证明论文定位阶段使用 PSA×SAF，因为当前 `VIT\models\Deit.py:522` 的最终活动赋值是 `cams = feature_map`，即 SAF only。

## 六、源码版本与运行链

### 6.1 P2/PPCAM 相关源码候选

| 路径 | SHA256 | 作用与关键结论 | 运行证据 |
|---|---|---|---|
| `VIT\models\Deit.py` | `92D595DD3D5B4193273A5462A481CC795D13C6E0567FD76EA4310A227E8C14DE` | 当前活动 T4；`Block2:271–317`、`Attention_chan2:188–220`；440 工厂 `617–635`；当前 P2 最终 SAF only | 与 78.36 checkpoint 高置信关联；与 EXP-A1 直接闭环 |
| `VIT\1225最新的train.py` | `346A9A729EAF749B8CCD7537024746162F487C74D14889FABAF53D56576EFE7B` | 当前 440 灰度训练入口；`pretrained=False`；100 epochs、batch 8、AdamW、cosine、AMP、train `drop_last=True` | 与 78.36 日志/配置高置信一致 |
| `TS-CAM\lib\models\deit.py` | `B54B2EB2D159636A9FA98DC8BA0F38E505F7895D8CB7CD8072201F0FF864FE44` | `71–541` 为用户确认的“p2模型 小论文代码”；训练是 T4，eval `cam=PSA`，最终 `cams=cam*feature_map` 即 PSA×SAF；该段整段注释 | 只有代码身份与公式证据；没有 87.36 运行闭环 |
| `TS-CAM\models_vit_tscam_和vis相关.py` | `5D2DE49925D65D725C06952BA7469FBB28A7C8A1DA2BD67D9AA84A60A7D9A57C` | 活动 T4/PSA×SAF 副本 | 有历史定位使用线索，但无 87.36 checkpoint 绑定 |
| `可以使用到论文里的结果\models_vit_tscam_和vis相关.py` | `6ECF9DCA016AEA3B981EC8457D83C22779CFE3B8A8EABB75386AFC8031816A0C` | 活动 T4/PSA×SAF 副本；用于五张论文式可视化脚本 | `loc_tscam.py` 指向 64.47% TS-CAM P2 checkpoint，不是 87.36 |
| `TS-CAM\亮度测试代码\models_vit_tscam_和vis相关.py` | `CDC5257B6BD667CB61586B914410D7803296F834C2AE29BBC299CA51B54FD6B4` | 历史亮度测试副本，P2 段并非当前主要活动链 | 无 87.36 证据 |

另检查的训练/评价副本及 SHA256：

- `TS-CAM\train.py` — `31B5804242EBCF4923AB36D837CE6690C39F4DEDC85F51997CC62FE60726F3F5`
- `TS-CAM\eval_loc.py` — `68E84EB96E24E5C54EE0B21782E6103382AA8719045E79F4EEA2235C4680A176`
- `TS-CAM\vis.py` — `C082A3F124B4ED630FDC94BD0FE5AB3B8C5504EC3BBD4AE44C66C4EC8BC9FC88`
- `VIT\train_vit.py` — `CE5F52FA71CE518E897C81D8C7778F2309D44B3D9ADFFCE30A9D7FE937FA737C`
- `VIT\eval_loc.py` — `C7533F9D2991B1A8022F46F219251B09D58B4B6BD67E4324D717C7461E78A33F`
- `可以使用到论文里的结果\loc_tscam.py` — `F8B3611E1B0DA7B3CDEFD0DCD0171148B7457BA6A09F78004DFD63ED6EE0701F`
- BackgroundCAM/CATR/根目录 ViT 副本也已检查；其 import、结构或 checkpoint 不是 PPCAM 87.36 候选。

### 6.2 能否证明 T4 Block2 + Attention_chan2

- 对当前 EXP-A1 A1：可以直接证明。
- 对 `p2_440_22`：可证明属于“8 层通道 Block、含 norm3”的相同参数结构族；结合当前入口和配置，高置信是 T4。但 T3 和 T4 可以产生相同 key 名和 shape，旧运行没有源码哈希，因此不能提升为直接证明。
- 对尚未找到的 87.36 checkpoint：**无法证明**，因为目标 checkpoint 本身不存在于第一阶段范围内。

### 6.3 能否证明定位使用 PSA×SAF

- 论文指称注释源码明确表达 PSA×SAF：`TS-CAM\lib\models\deit.py:529–532`。
- `可以使用到论文里的结果` 的模型副本也活动地执行 PSA×SAF，但其 `loc_tscam.py` 指向内部只有 64.47% 的 TS-CAM P2 checkpoint。
- 当前 `VIT\models\Deit.py` 的活动 P2 返回是 SAF only。
- 因此可以证明“项目中写过且使用过 PSA×SAF 路径”，不能证明“87.36 checkpoint 的论文定位输出就是由该路径生成”。

## 七、历史定位输出审计

最接近 P2 的旧定位日志：

- 路径：`a_correct_result\vit_p2_0.03_0.1_2025_12_17\log.txt`
- SHA256：`B98D98CAD0373BB18B31AB00495CB1F1BDDEAFFA375F3AF5C445C04A7EE5C8EE`
- 创建/修改：2025-12-17 11:00:10 / 11:00:13
- 入口文字：`TS-CAM/eval_loc.py`
- 数据：39 张 `data\Aurora\loc_test`，`box.txt` 读取 39 个首框
- 结果：TP=29、FP=10、FN=0、P=0.7436、R=1.0000
- 协议：`top_ratio=0.03`、`IoU>=0.1`、只保留最大连通域
- 加载异常：缺 `head.weight/head.bias`，并有 12 层 `attn_chan`/`norm3` unexpected；脚本使用 `strict=False`

该日志没有记录 checkpoint SHA256，当前 `TS-CAM\eval_loc.py` 又已指向标准 `_tscam` checkpoint，说明运行时可能临时切换过路径。它最多是历史 P2 定位运行线索，不能与某个 checkpoint 唯一绑定，也不符合论文 150 张、绝对阈值 0.2、IoU>0.5、多框一对一协议。

`可以使用到论文里的结果` 保存了 CAM/CATR/P2/TSCAM 各约五张可视化图；目录名和图片只能证明曾为论文插图挑选结果，不能证明 Table I 的原始汇总。

## 八、数据与 87.36 评价口径线索

### 8.1 现存两版数据配置

| 运行/目录 | train | val | 类别分布 | 证据 |
|---|---:|---:|---|---|
| 78.36 `p2_440_22` / `Aurora-tscam调整后` | 4380 | 1095 | train 1922/2458；val 460/635 | checkpoint cfg、class_weight、日志一致 |
| 74.16 调整前 P2 / `Aurora-tscam` | 4380 | 1095 | train 1968/2412；val 492/603 | checkpoint cfg、日志一致 |

90 张目录重标注的净分布变化为 train `0→1` 46、val `0→1` 32；此前文件级审计确认实际由 train 52 张 `0→1`、6 张 `1→0`、val 32 张 `0→1` 组成，共 90 张。78.36 run 的类别权重和统计表明调整已生效。

值得注意但不能单独作为来源证据的是：论文写出的“603 张 validation”恰好等于未调整版 `val/1` 的正类数量，而不是现存任一完整 validation 总数。它可能反映旧文档统计口径、抄录或另一数据版本，当前无法判断。

### 8.2 四舍五入口径检查

若 accuracy 是“正确样本数 / 全部样本数”并最终保留两位小数：

| 分母 | 是否存在整数正确数可四舍五入为 87.36% |
|---:|---|
| 603 | 无 |
| 1095 | 无 |
| 4380 | 无 |
| 635 | 无 |
| 4376（旧 train `drop_last=True` 实际曝光数） | `3823/4376=87.362888%` |
| 5475（当前完整分类池） | `4783/5475=87.360731%` |

因此，87.36 可能涉及不同样本集合、batch accuracy 平均、多次运行均值、训练集口径或手工结果；没有原始逐样本预测或计算脚本时，不能确定其属于 validation、test 还是其他口径。

## 九、候选证据链

| 候选链 | checkpoint | 训练日志 | 运行源码 | 数据配置 | 分类评价 | 定位评价 | 论文表格 | 等级 |
|---|---|---|---|---|---|---|---|---|
| 440 灰度 `p2_440_22` | 有，78.3562% | 有，完全匹配 | 当前源码高置信，未冻结哈希 | 调整后 4380/1095 | 有 | 仅后来 PILOT/遗留协议，不是论文 | 不匹配 87.36 | 2；对 87.36 为 5 |
| 调整前 VIT P2 | 有，74.1553% | 有，完全匹配 | 旧工厂结构可还原，未冻结哈希 | 未调整 4380/1095 | 有 | 无唯一闭环 | 不匹配 | 2；对 87.36 为 5 |
| TS-CAM 224 P2 | 有，64.4749% | 有，但日志 `MODEL.ARCH`/保存目录命名存在不一致 | 有历史副本，无运行哈希 | `Aurora-tscam` | 有 | 39 张 P2 日志仅可高置信关联 | 不匹配 | 2/3；对 87.36 为 5 |
| 论文指称 T4+PSA×SAF 源码 | **缺** | **缺** | 有，整段注释且身份由用户确认 | 缺唯一配置 | 只有论文数字 | 有公式/代码，无原始输出 | 只有转录数字 | 4 |
| `可以使用到论文里的结果` | 指向 64.47% P2 | 无 87.36 日志 | 有 PSA×SAF 副本 | 只处理选定图 | 无 | 五张可视化 | 无汇总链 | 4 |

## 十、八种可能性的证据判断

| 可能性 | 当前判断 | 依据 |
|---|---|---|
| 1. 存在尚未发现的 87.36 checkpoint | **第一阶段范围外仍可能；范围内未找到** | 85 个 `.pth` 已逐一解析；压缩包无模型文件 |
| 2. 87.36 来自不同数据划分 | **可能，无法确认** | 论文 5475/603 与现存 4380/1095 不一致；无论文 split manifest |
| 3. 87.36 来自 test 而非 validation | **可能，无法确认** | 没有对应 test 清单、逐样本预测或原始评价日志 |
| 4. 使用不同 accuracy 计算方式 | **有现实可能，无法确认** | 87.36 与 603/1095 等权整数计数不相容；可能是 batch 平均或其他口径 |
| 5. 使用不同数据版本 | **可能，无法确认** | 存在未调整/调整后目录及已失效的历史绝对路径；目标 run 无 manifest |
| 6. 使用 pretrained 或其他初始化 | **可能，无法确认** | 源码支持 pretrained 分支；目标 checkpoint 缺失。现存 78.36 脚本明确 `pretrained=False`，但不能外推到 87.36 |
| 7. 87.36 来自另一模型或另一日志 | **可能，无法确认** | 表格可能手工汇总；范围内无原始数字链条 |
| 8. 论文表格手工录入或笔误 | **不能排除，无法确认** | 只存在论文/规划中的数字，且分母口径矛盾；没有修订记录或原表可证实 |

## 十一、最终问题逐项回答

1. **是否找到 87.36% 对应 checkpoint？**
   - 没有。在 `D:\Study\classification` 第一阶段范围内未找到。

2. **最可信候选的完整路径？**
   - `D:\Study\classification\VIT\result\p2_440_22\model_best.pth`。它最可信地代表当前 440 灰度 P2 旧 run，但不是 87.36 checkpoint。

3. **checkpoint 内部记录的准确率？**
   - `best_acc=0.7835616438356164`，即 78.3562%；`epoch=95`（对应日志 one-based epoch 96）。

4. **是否找到配套训练日志？**
   - 对 78.36 候选找到了：`D:\Study\classification\VIT\result\p2_440_22\trainlog.txt`。对 87.36 没有找到。

5. **是否找到对应运行源码？**
   - 对 78.36 有高置信源码候选 `VIT\1225最新的train.py` + `VIT\models\Deit.py`，但运行时未保存源码哈希。对 87.36 没有对应运行源码闭环。

6. **能否证明使用 T4 Block2 + Attention_chan2？**
   - 不能对 87.36 证明。对 78.36 只能做到高置信关联：结构、层数、shape、入口和日志均支持 T4，但 state_dict schema 不能排除同键形状的 T3 行为。

7. **能否证明定位使用 PSA×SAF？**
   - 不能对 87.36 证明。可以证明论文指称注释源码和若干历史副本实现了 PSA×SAF；无法把它们与 87.36 checkpoint、150 张评价输出和论文表格唯一绑定。

8. **87.36 最可能属于 validation、test 还是其他口径？**
   - **无法判断。** 现有证据不足以在三者中做可靠排序。算术上它不符合 603/1095 张标准逐样本 validation accuracy，故“其他口径或不同数据集”必须保留，但不能据此改称训练 accuracy。

9. **当前 78.36% 的 `p2_440_22` 能否替代论文 checkpoint？**
   - 不能。指标不同，定位活动返回也与论文公式不同，且论文数据/评价协议未恢复。它只能作为遗留 P2 候选或探索性诊断 checkpoint。

10. **若未找到，恢复论文原实验最缺少什么材料？**
    - 87.36 原始 checkpoint 及 SHA256；
    - 与其同 run 的完整训练日志或事件文件；
    - 运行时 `Deit.py`、`train.py` 和依赖版本快照；
    - 5475/603 的文件级 split manifest、类别映射和逐样本预测；
    - 150 张定位图、多框标注、原始评价脚本和逐框匹配输出；
    - Table I/Table II 的原始 Excel/Word/LaTeX 汇总或计算记录。

11. **下一步是否需要扩大到 `D:\Study` 或整个 D 盘？**
    - 建议在用户确认后先扩大到 **`D:\Study`**。重点查旧绝对路径 `D:\Study\Aurora-tscam`、同级重复项目、下载/备份压缩包、旧 IDE 输出和训练目录。只有 `D:\Study` 仍无结果，再评估是否扫描整个 D 盘；不建议直接全盘搜索。

## 十二、停止状态

本报告完成后停止。未扩大到 `D:\Study` 或整个 D 盘，未运行任何实验或模型 forward。
