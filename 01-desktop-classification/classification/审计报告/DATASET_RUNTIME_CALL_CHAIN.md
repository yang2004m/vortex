# PPCAM 数据集运行时调用链核验

审计日期：2026-07-16  
审计范围：PPCAM、TS-CAM、CAM/ResNet、B-CAM、CATR 的训练、分类验证和定位入口  
审计方式：只读源码、日志、checkpoint ZIP/pickle 静态元数据、目录统计、文件签名与 SHA-256；未调用 `torch.load`，未反序列化 tensor，未实例化或运行模型。

## 1. 证据等级

本报告的每项结论只使用以下等级：

- **A**：代码与日志闭环确认。
- **B**：代码确认但日志缺失。
- **C**：仅文件数量和时间支持。
- **D**：仅目录名称推测。
- **E**：无法确认，或当前调用链不能成立。

说明：代码、日志、checkpoint 静态元数据和文件统计可能分别支持同一对象的不同属性，因此“数据根归属”和“训练时精确源码版本”会分开评级。

## 2. 对 Claude 材料的独立复核

| 项目 | 独立核验结果 | 等级 |
|---|---|---|
| `data/Aurora/label.txt` | 5475 个非空记录、5475 个唯一文件名，和 `image/` 一一对应；不是 5474 行 | C |
| `data/Aurora/box.txt` | 39 行、39 个唯一文件名、45 个 GT 框、5 张多框图；不是 38 行 | C |
| `data/Aurora/loc_test` 标注覆盖 | 39 张图全部能在 `box.txt` 找到对应行，无漏标图 | C |
| `Aurora-tscam` 的生成来源 | 与 `Aurora/train+val` 全量哈希一致，但现存 `data-split.py` 只生成 `Aurora/train` 和 `Aurora/val`，不能证明它生成了 `Aurora-tscam` | C |
| TS-CAM“没有PSAM”日志 | 日志为 GBK 编码；正确解码后 `DATADIR` 是 `Aurora-tscam调整后`，不是原始 `Aurora-tscam` | A |
| CATR checkpoint 路径 | `CATR/train.py` 和 checkpoint 内嵌参数均写 `CDTR/result`，现有文件却在 `CATR/result`，无日志或移动记录闭环 | E |

## 3. PPCAM 当前训练调用链

### 3.1 入口到模型

```text
VIT/1225最新的train.py:20
  from models import deit_p2_base_patch16_224
→ VIT/models/__init__.py:5
→ VIT/models/Deit.py:617-620
  deit_p2_base_patch16_224(...)
→ Deit.py:618
  p2(... img_size=440, patch_size=22, in_chans=1,
       embed_dim=512, depth=8, num_heads=8)
→ Deit.py:454
  class p2(p2Former)
→ Deit.py:368-410
  p2Former
→ Deit.py:396-401
  Block2 × 8
→ Deit.py:271-317
  空间注意力 + Attention_chan2
→ Deit.py:454-460
  Conv2d 分类头
→ Deit.py:469-510
  feature → head → GAP → logits
```

工厂名包含 `patch16_224`，但当前真实参数是 440×440、patch 22；不能根据工厂名推断输入规格。

**结论：当前 PPCAM 模型工厂调用链由代码确认，且 checkpoint 静态结构与之匹配。等级：B。**

静态读取 checkpoint ZIP 中 `data.pkl` 得到 152 个 state 键，关键 shape 为：

- `pos_embed=(1,401,512)`；
- `patch_embed.proj.weight=(512,1,22,22)`；
- `head.weight=(2,512,3,3)`；
- `head.bias=(2,)`；
- block 编号为 0–7。

该检查没有执行运行时 `load_state_dict`，所以不提升为运行加载验证。

### 3.2 参数、数据和输出

```text
VIT/1225最新的train.py
→ CFG()，无 argparse、无 sys.argv 覆盖
→ data_root = D:\Study\classification\data\Aurora-tscam调整后
→ train_dir = data_root/train
→ val_dir   = data_root/val
→ torchvision.datasets.ImageFolder
→ 子目录 0、1 自动形成 classes=['0','1'] 和整数标签
→ train transform：Resize440、Grayscale(1)、HFlip、ColorJitter、ToTensor、Normalize(0.5,0.5)
→ val transform：Resize440、Grayscale(1)、ToTensor、Normalize(0.5,0.5)
→ train batch=8、shuffle=True、drop_last=True
→ val batch=8、shuffle=False、drop_last=False
→ train=4380（1922/2458），val=1095（460/635）
→ out_dir = VIT/result/p2_440_22
→ model_best.pth
→ trainlog.txt（外部保存的控制台输出）
```

代码证据：`VIT/1225最新的train.py:23-41,54-69,173-235,247-260`。  
日志证据：`VIT/result/p2_440_22/trainlog.txt:1-10,323-339`。  
checkpoint 静态元数据还直接包含相同 `data_root`、`out_dir`、`img_size=440`、`batch_size=8`、`epoch=95`、`best_acc=0.7835616438356164`、classes 和 class weight。

**结论：`p2_440_22/model_best.pth` 的运行数据根是 `data/Aurora-tscam调整后`。等级：A。**

由于 `drop_last=True`，每个训练 epoch 的 DataLoader 只向优化步骤提供 4376 张，随机排列末尾4张当轮不进入梯度计算；dataset 长度仍是4380。

所有数据根和输出根都是绝对路径，working directory 不改变这些路径。脚本采用 `from models`，由脚本绝对路径启动时会从 `VIT/models` 解析；日志首行也显示以脚本绝对路径启动。

### 3.3 分类验证

当前分类验证不是独立程序：

```text
train.py:188-212 ImageFolder(val) + val DataLoader
→ train.py:89-134 evaluate(...)
→ train.py:235 每个 epoch 调用
→ train.py:247-260 依据 val accuracy 覆盖 model_best.pth
```

日志记录最佳验证准确率 78.36%，发生在显示 epoch 96；checkpoint 的零起始 `epoch=95` 与之对应。

**结论：PPCAM 分类验证只在训练入口内部闭环；未找到加载 `p2_440_22` 后独立复评的正式入口。等级：A。**

`train.py` 本身没有写 `trainlog.txt` 的逻辑；该文件包含 IDE 的 `Process finished with exit code 0`，应视为外部保存的控制台记录。

### 3.4 训练源码冻结风险

| 对象 | CreationTime | LastWriteTime |
|---|---|---|
| `data/Aurora-tscam调整后` 类目录 | 2025-12-25 16:47 前已存在 | 最晚 2025-12-25 18:30:55 |
| `VIT/models/Deit.py` | 2025-12-25 16:13:06 | 2025-12-25 21:20:59 |
| `VIT/1225最新的train.py` | 2025-12-25 21:07:23 | 2025-12-25 22:02:23 |
| `model_best.pth` | 2025-12-25 21:38:34 | 2025-12-25 23:39:40 |
| `trainlog.txt` | 2025-12-26 15:08:04 | 2025-12-26 15:10:00 |

数据目录在 checkpoint 保存前已稳定，支持数据根归属；但 `train.py` 在首次和最终 best 保存之间被修改，且没有训练时源码 hash 或 commit。

**结论：checkpoint 的训练时精确 Python 源码版本无法冻结。等级：E。**

### 3.5 PPCAM 定位入口

全项目 Python 搜索中，`p2_440_22` 只出现在训练链。`VIT/eval_loc.py` 导入 `aurora_catr_440_p22` 并加载 `CATR/result/model_best.pth`；`TS-CAM/eval_loc.py` 使用独立 TS-CAM 实现。二者都不是当前 `VIT/models/Deit.py` 的 PPCAM 定位入口。

**结论：当前项目没有找到有效 PPCAM 定位评价调用链。等级：E。**

## 4. TS-CAM

### 4.1 当前训练入口

```text
TS-CAM/train.py
→ init_cfg_and_args()，无 argparse/CLI 覆盖
→ model = deit_tscam_base_patch16_224
→ data_root = data/Aurora-tscam调整后
→ ImageFolder(root/train), ImageFolder(root/val)
→ 标签来自 0/1 子目录
→ train：Resize440、RandomResizedCrop224(scale=.5–1)、HFlip、ImageNet Normalize
→ val：Resize440、CenterCrop224、ImageNet Normalize
→ batch=32/32、shuffle=True/False、workers=4
→ train=4380、val=1095
→ 以 TS-CAM/train.py 所在目录为 ROOT_DIR
→ TS-CAM/ckpt_cls/AuroraBinary/<model>_CLS_SEED26_BS32_<timestamp>
→ Log_<timestamp>.txt、ckpt/model_epoch*.pth、ckpt/model_best.pth
```

代码证据：`TS-CAM/train.py:98-152,184-232,359-412`。12月29日“没有psam”日志按 GBK 解码后记录相同 data root、Resize440/Crop224、4380/1095、batch32。

**结论：当前 TS-CAM 训练配置使用 `Aurora-tscam调整后`。等级：A。**

当前 `lib/models/deit.py` 中同名 factory 实际为 patch22/embed512/depth8/heads8，而当前定位脚本手工构造 patch16/embed768/depth12/heads12；训练和定位模型定义不接通。

**结论：当前 TS-CAM 训练入口与定位入口的模型结构不能闭环。等级：E。**

历史日志映射：

| 历史目录 | 日志中的 data root | train/val | 数据运行结论 | 现目录 checkpoint 精确绑定 |
|---|---|---:|---|---|
| `..._tscam`（12/15） | `Aurora-tscam` | 4380/1095 | A | C |
| `..._p2`（12/16） | `Aurora-tscam` | 4380/1095 | A | C |
| `...CLS...`（12/17） | `Aurora-tscam` | 4380/1095 | A | C |
| `..._没有psam`（12/29） | `Aurora-tscam调整后` | 4380/1095 | A | C |

日志中的原始 `SAVE_DIR` 与部分现文件夹名不同，且没有 checkpoint hash；前三份日志还不完整。因此日志能确认运行的数据根，不能严格证明现目录内每个 `model_best.pth` 未被移动或替换。

### 4.2 当前定位入口

```text
TS-CAM/eval_loc.py
→ 无 CLI，全部硬编码
→ standard TS-CAM checkpoint
→ data/Aurora/loc_test（手工 os.walk）
→ RGB Resize224、ImageNet Normalize、逐图 batch=1
→ data/Aurora/box.txt
→ 只读取每行首个 GT 框
→ top_ratio=.03、IoU=.1、只取最大连通域
→ newresult/tscam
```

**结论：当前 TS-CAM 定位代码的数据路径由代码确认，但缺少能绑定当前源码和 checkpoint 的正式日志。等级：B。**

该脚本的39张遗留定位协议不能作为论文150张、多框、t=0.2、IoU>0.5协议的实现。

`TS-CAM/lib/datasets/aurora.py` 不在当前 `train.py` 或 `eval_loc.py` 调用链中。它期待 `images/`、`images.txt`、`image_class_labels.txt`、`train_test_split.txt`，定位模式期待 `loc_images/`；当前 `data/Aurora` 不具备这些结构。

**结论：该 dataset 类是未接通的遗留实现。等级：B。**

## 5. CAM / ResNet

### 5.1 历史训练链

```text
train_resnet18.py
→ 无 CLI，硬编码 DATA_ROOT=data/Aurora
→ ImageFolder(Aurora/train), ImageFolder(Aurora/val)
→ 0/1 子目录标签
→ train：Resize224、HFlip、RandomCrop、ImageNet Normalize
→ val：Resize224、ImageNet Normalize
→ batch=128
→ train=4380、val=1095
→ result/aurora_resnet_cam
→ *_best.pth、*_last.pth、*_train.log
```

`result/aurora_resnet_cam/...180713_train.log` 明确记录 classes、ResNetCAM、20轮和 checkpoint 保存路径；目录和源码时间也与运行相邻。

**结论：ResNetCAM 历史训练使用 `data/Aurora/train|val`。等级：A。**

另有标准 torchvision ResNet18 的完整日志和 checkpoint；该次运行早于当前脚本 mtime，数据根只能由同目录数量和历史文件关系支持。

**结论：标准 ResNet18 历史 checkpoint 的精确训练源码无法冻结。等级：E。**

当前项目缺少顶层 import 所需的 `models/ResNetCAM.py`，因此当前 `train_resnet18.py` 会在分支选择前导入失败。

**结论：当前 CAM/ResNet 训练入口不可运行。等级：E。**

### 5.2 定位入口

`eval_loc_resnet.py` 指向 ResNetCAM checkpoint、`Aurora/loc_test`、`box.txt`，但实际构造 torchvision ResNet18 并 `strict=False` 加载。checkpoint 静态键是 `features.*`、`cam_conv.*`，而 torchvision ResNet18 需要 `conv1.*`、`layer*.*`、`fc.*`；现有39张输出还早于当前脚本版本。

**结论：当前 ResNet 定位脚本不能作为有效评价入口。等级：E。**

## 6. B-CAM

### 6.1 训练入口

```text
BackgroundCAM/train.py
→ init_cfg_and_args()，无 CLI
→ data/Aurora-tscam
→ torchvision ImageFolder(train/val)
→ 0/1 子目录标签
→ train：Resize256、RandomResizedCrop224、HFlip、ImageNet Normalize
→ val：Resize256、CenterCrop224、ImageNet Normalize
→ batch=32/32
→ train=4380、val=1095
→ BackgroundCAM/ckpt_cls/AuroraBinary/<timestamp>
→ Log_<timestamp>.txt、ckpt/model_epoch*.pth、ckpt/model_best.pth
```

日志明确记录 4380/1095、classes、137 个训练 batch、60轮和 best；训练脚本 mtime 早于运行。

**结论：B-CAM 训练使用 `data/Aurora-tscam`。等级：A。**

当前 `BackgroundCAM/network.py` 晚于 checkpoint 修改，训练时模型源码无 hash。

**结论：B-CAM checkpoint 与当前模型源码版本无法冻结。等级：E。**

### 6.2 定位入口

`BackgroundCAM/eval_loc.py` 活跃段指向 best checkpoint 和 `Aurora/loc_test`，RGB224、逐图 batch=1、固定 bg threshold=.75，做 connected components 但 `MAX_BOXES=1`。它不读取 `box.txt`，不计算 TP/FP/FN/P/R/F1。`a_correct_result/bcam` 有273张图，等于39×7，时间与脚本相邻。

**结论：该文件只是 B-CAM 定位可视化入口，不是定位评价入口。等级：B。**

**结论：现有273张输出与该39图流程的关联仅由数量和时间支持。等级：C。**

## 7. CATR

### 7.1 `CATR/train.py`

```text
CATR/train.py:369-434 make_args()，无 CLI
→ data_path=data/Aurora-tscam
→ ImageFolderWithPath(ImageFolder)
→ train/0,1 和 val/0,1
→ train：timm ImageNet augmentation，input224
→ val：Resize256、CenterCrop224、ImageNet Normalize
→ batch=16，train drop_last=True
→ train=4380、val=1095
→ 声明 output_dir=D:/Study/classification/CDTR/result
→ model_best.pth
→ 只打印控制台，无日志文件
```

现有 `CATR/result/model_best.pth` 的静态元数据包含相同 `data_path`、`output_dir=.../CDTR/result` 和模型名 `deit_small_patch16_224_CATR_cub`。

**结论：该 checkpoint 的数据根是 `data/Aurora-tscam`。等级：B。**

当前 `CDTR/result` 不存在，checkpoint 实际位于 `CATR/result`；没有日志、复制记录或 hash 记录，且 `train.py` mtime 晚于 checkpoint。

**结论：声明输出目录、现有 checkpoint 位置和训练源码不能闭环。等级：E。**

`CATR/main.py` 是上游 CUB/ILSVRC CLI，默认相对路径 `./datasets/CUB` 会相对于进程 working directory 解析，也可被 CLI 覆盖。checkpoint 的 args 形态与 `CATR/train.py` 相符，没有证据表明它来自 `main.py`。

**结论：`CATR/main.py` 与当前 Aurora checkpoint 无法建立调用关系。等级：E。**

### 7.2 `VIT/train_CATR.py`

该文件是另一个独立 CATR 候选：硬编码 `Aurora-tscam调整后`、grayscale440、batch8，并声明输出 `VIT/result/CATR/有预训练`。`VIT/result/CATR/model_best.pth` 静态元数据支持调整后数据根，但声明子目录不存在、无日志且源码晚于 checkpoint。

**结论：该 checkpoint 的数据根映射由代码和 checkpoint 元数据支持，但无日志。等级：B。**

### 7.3 当前定位入口

`VIT/eval_loc.py` 加载的是 `CATR/result/model_best.pth`，读取 `Aurora/loc_test` 和 `box.txt`，grayscale440、top_ratio=.03、IoU=.1、逐图 batch=1。

但 checkpoint 模型为 `deit_small_patch16_224_CATR_cub`，入口实例化 `VIT.models.CATR.aurora_catr_440_p22`；后者真实 factory 是224/16/1ch/384/depth12/heads6，且入口用 `strict=True`。两套 block/head 命名和 shape 不同，输入440也与模型 img_size224冲突。

**结论：当前 CATR 定位脚本不能完成其声明的 checkpoint 加载链，不能作为评价入口。等级：E。**

## 8. 数据目录引用状态

| 路径 | 被核验的单一角色 | 当前代码状态 | 等级 |
|---|---|---|---|
| `data/Aurora` | ResNetCAM 历史训练 | `train_resnet18.py` 硬编码，日志和 checkpoint 闭环 | A |
| `data/Aurora/loc_test`、`box.txt` | 当前遗留定位代码输入 | TS-CAM、ResNet、CATR 引用两者；B-CAM只读图像 | B |
| `data/Aurora-tscam` | B-CAM 训练 | 代码、日志和计数闭环 | A |
| `data/Aurora-tscam` | CATR custom 训练 | 代码和 checkpoint 静态参数一致，无训练日志 | B |
| `data/Aurora-tscam调整后` | 当前 PPCAM 训练 | 代码、日志、checkpoint 静态 cfg 闭环 | A |
| `data/Aurora-tscam调整后` | 当前 TS-CAM 训练配置 | 代码和正确解码的12/29日志闭环 | A |
| `data/Aurora-Vortex-Classification-Dataset` | 后期分类副本 | 全项目 Python 未找到引用；与未调整目录全量哈希相同 | C |
| `D:/Study/Aurora-tscam` | `过去式.csv` 历史路径 | 当前不存在，只有635条历史输出记录支持 | C |
| `CATR/main.py` 的 `./datasets/CUB` | 上游默认数据 | 相对默认参数，可被 CLI 覆盖，不是已证 Aurora 链 | B |

“活跃硬编码”只表示源码当前未注释，不表示入口可成功运行；可运行性已在各模型章节单独评级。

## 9. ImageFolder、working directory 和覆盖规则

1. PPCAM、TS-CAM、ResNet、B-CAM、`CATR/train.py` 都直接使用 `torchvision.datasets.ImageFolder` 或其轻量子类。ImageFolder 递归读取类子目录，并按排序后的目录名自动生成标签；当前是 `0→0、1→1`。**等级：B。**
2. 上述 Aurora data roots 都是绝对路径，working directory 不改变数据定位。PPCAM、ResNet、CATR 的输出也是绝对路径；TS-CAM 和 B-CAM 的输出以各自 `__file__` 目录为根。**等级：B。**
3. 当前 PPCAM、TS-CAM、ResNet、B-CAM、`CATR/train.py` 不解析 CLI，默认 data root 不会被命令行覆盖。`CATR/main.py` 有 CLI 覆盖能力，但不是现 checkpoint 的已证入口。**等级：B。**
4. 现存 `data/Aurora/data-split.py` 只按 `train.txt`、`val.txt` 从 `Aurora/image` 复制到 `Aurora/train|val`；未找到生成 `Aurora-tscam` 或执行90项重标注的脚本。**等级：B。**

## 10. 目录内容关系

全量 SHA-256 结果：

| 比较 | 条目 | only A | only B | hash 不同 | 等级 |
|---|---:|---:|---:|---:|---|
| `Aurora/image` vs `Aurora/train+val`（按文件名） | 5475 | 0 | 0 | 0 | C |
| `Aurora/train+val` vs `Aurora-tscam`（含 split/class） | 5475 | 0 | 0 | 0 | C |
| `Aurora-tscam` vs `Aurora-Vortex-Classification-Dataset` | 5475 | 0 | 0 | 0 | C |
| `Aurora-tscam` vs `Aurora-tscam调整后`（忽略 class、保留 split/name） | 5475 | 0 | 0 | 0 | C |

“调整后”没有 train↔val 移动，只改变90个类别目录：train `0→1` 52、train `1→0` 6、val `0→1` 32。`Aurora/train.txt|val.txt` 与未调整三份目录的 split/label 完全相符；与调整后目录有90个标签差异。

所有分类文件扩展名均为 `.jpg`，但文件签名是 PNG 5360张、JPEG 115张；全部440×440。39张 `loc_test` 均为真实 JPEG、440×440。

**结论：三个分类副本的图像内容相同，“调整后”的实质差异是90个目录标签；文件名扩展名不能代表真实编码。等级：C。**

## 11. 重复与时间相邻泄漏

以 `Aurora-tscam调整后` 为当前 PPCAM 数据视图独立统计：

- train/val 同文件名：0；
- train/val 精确 SHA-256 重复组：0；
- 去除 `r_`、`c_`、`h_`、`m_` 前缀并按时间戳归一后，共1218个规范帧组；其中773组跨 train/val，影响3500个文件；
- train/val 时间差不超过10/60/300秒的文件对：3946/8415/15366；
- `loc_test` 与 train/val 在60秒内分别有69/13对。

**结论：没有字节级 train/val 重复，但存在大规模同源帧和时间相邻帧泄漏风险。等级：C。**

## 12. 总体判定

- **PPCAM 数据根归属：A。** `p2_440_22` 使用调整后4380/1095目录。
- **PPCAM 精确训练源码：E。** 训练过程中脚本被修改，未冻结 hash/commit。
- **PPCAM 定位入口：E。** 当前没有找到。
- **TS-CAM 当前训练数据根：A。** 当前配置使用调整后目录。
- **TS-CAM 当前训练—定位模型接通：E。** 两端构造参数不一致。
- **ResNetCAM 历史训练数据链：A。** 日志、代码和输出闭环。
- **ResNetCAM 当前训练和定位可用性：E。** 缺模块且定位加载错模型。
- **B-CAM 训练数据链：A。** 日志与未调整目录闭环。
- **B-CAM 定位代码角色：B。** 只有可视化，无GT评价。
- **CATR 训练数据根：B。** 代码和 checkpoint 静态参数支持，日志缺失。
- **CATR checkpoint 位置和当前定位入口：E。** 输出路径和模型结构不闭环。
- **数据重复关系与泄漏风险：C。** 图像副本可由哈希确认，但90项重标注来源和正式划分生成过程未保存。

当前审计没有运行训练、推理、smoke test、模型加载或任何实验。
