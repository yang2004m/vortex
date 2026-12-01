# PPCAM/P2 代码版本溯源审计

- 审计时间：2026-07-17 12:28:21（Asia/Singapore）
- 项目根目录：`D:\Study\classification`
- 审计对象：EXP-A1 的 A1（Spatial+Channel Block2）分类模型及其与历史 P2/PPCAM 路径的关系
- 审计方式：只读全文搜索、源码逐段比较、EXP-A1 清单/配置/哈希核对、checkpoint 元数据与 `state_dict` 键及 shape 核对
- 未执行：训练、模型 `forward`、定位评价、源码修改、checkpoint 修改、Git 提交

## 结论摘要

1. **EXP-A1 正确实现了当前活动 A1 的分类路径。** EXP-A1 固定导入 `D:\Study\classification\VIT\models\Deit.py` 中的 `deit_p2_base_patch16_224`，先构造 `p2 -> p2Former -> Block2×8`，再用独立的分类消融包装器替换为等价的 `ClassificationBlock2×8`。保存的源码 SHA256、resolved config、run manifest 和 checkpoint provenance 相互一致。
2. **没有证据表明 EXP-A1 使用了错误文件或错误工厂。** 它未调用 `deit_tscam_base_patch16_224`、`TSCAM` 或任何被注释的历史代码。
3. **当前活动 A1 与注释版完整 PSAM 的分类训练路径相同。** 两段 `Block2` 的训练分支在去除注释符后逐行一致；对应的完整分类路径在仅统一类名后也逐行一致。PSAM 重构及 `PSA × SAF` 只位于 `eval` 定位返回路径，未进入训练态 logits，因此该定位返回被注释/改成 SAF-only 不影响分类训练结果及梯度。
4. **没有足够证据证明 EXP-A1 使用的就是旧论文 87.36% 对应代码。** 目前只能证明同结构族和明确的当前源码来源；无法取得论文运行时源码哈希、论文最终 checkpoint、匹配的数据划分及原始日志闭环。已知 `p2_440_22` 日志的最佳验证准确率是 78.36%，不是 87.36%。

## 1. 全项目候选实现清单

### 1.1 实质性模型实现

| 完整路径 | SHA256 | 活动/注释状态 | 工厂与主类 | Block2 分类分支 | eval/定位分支 | 分类头 | 训练导入与历史证据 |
|---|---|---|---|---|---|---|---|
| `D:\Study\classification\VIT\models\Deit.py` | `92D595DD3D5B4193273A5462A481CC795D13C6E0567FD76EA4310A227E8C14DE` | **当前 VIT 活动代码**；另含一段注释旧工厂 | 活动工厂 `deit_p2_base_patch16_224`；主类 `p2`/`p2Former`；另有活动 `deit_tscam_base_patch16_224`/`TSCAM` | 空间注意力；patch token 经 `norm3 + Attention_chan2`；双残差与 MLP | 执行 `q2 = q @ weights2`、`k2 = k @ weights2` 并生成 `new_weight`/PSA，但 `p2.forward` 当前最终返回 SAF-only | `Conv2d(512,2,3,padding=1)` + GAP | 被 `VIT/1225最新的train.py`、`VIT/train_vit.py` 和 EXP-A1 明确导入；`p2_440_22` checkpoint/log 与 440×440 结构匹配 |
| `D:\Study\classification\TS-CAM\lib\models\deit.py` | `B54B2EB2D159636A9FA98DC8BA0F38E505F7895D8CB7CD8072201F0FF864FE44` | 同一文件含两版：前半“p2模型 小论文代码”整段注释；后半“没有psam块”为活动代码 | 注释版包含 P2 风格 `TSCAM`；活动工厂 `deit_tscam_base_patch16_224`、主类 `TSCAM` | 注释完整 PSAM 版与当前 VIT Block2 训练分支逐行一致；活动无 PSAM 版分类公式也属同一 SA+Channel 拓扑 | 注释版返回 `new_weight` 并做 `PSA × SAF`；活动版仅返回原始空间 `weights` | 活动默认 512 维卷积头；实际工厂为 224/RGB、pos token 数 101 | `TS-CAM/train.py` 通过 timm 注册工厂训练；有 TS-CAM checkpoints/logs，但实际几何和 EXP-A1 不同 |
| `D:\Study\classification\TS-CAM\models_vit_tscam_和vis相关.py` | `5D2DE49925D65D725C06952BA7469FBB28A7C8A1DA2BD67D9AA84A60A7D9A57C` | 活动历史完整 PSAM 风格实现 | 未发现已注册的同名工厂；主类 `TSCAM` | 包含 `Attention_chan2`、`Block2`、`norm3` | 包含 q2/k2 重构和 `new_weight` | 卷积分类头 + GAP | 被 `TS-CAM/vis.py`、`TS-CAM/eval_loc.py` 用于定位；未发现训练入口导入 |
| `D:\Study\classification\可以使用到论文里的结果\models_vit_tscam_和vis相关.py` | `6ECF9DCA016AEA3B981EC8457D83C22779CFE3B8A8EABB75386AFC8031816A0C` | 活动历史完整 PSAM 风格实现 | 主类 `TSCAM` | 包含 `Attention_chan2`、`Block2`、`norm3` | 包含 q2/k2 重构和 `new_weight` | 卷积分类头 + GAP | 被同目录 `loc_tscam.py` 用于定位；未发现训练入口导入 |
| `D:\Study\classification\TS-CAM\亮度测试代码\models_vit_tscam_和vis相关.py` | `CDC5257B6BD667CB61586B914410D7803296F834C2AE29BBC299CA51B54FD6B4` | 前部 TSCAM 活动；后部 P2/`Attention_chan2`/`Block2` 整段注释 | 活动 `TSCAM`；注释历史 P2 候选 | P2 分类分支仅注释存在 | 完整 PSAM 相关段仅注释存在 | 活动 TSCAM 卷积头 + GAP | 仅见亮度/NPY/定位辅助用途，无 P2 训练闭环 |
| `D:\Study\classification\BackgroundCAM\lib\models\deit.py` | `C10B4AA0EB507A6DBBDEF37B6220B658EB13A96FD72057D65EEC7650095997D2` | 标准 TSCAM 活动；P2/Block2 历史段注释 | `deit_tscam_base_patch16_224`/`TSCAM` | P2 分支未活动 | 无当前 P2/PSA 活动返回 | 标准 TSCAM 卷积头 + GAP | 属 BackgroundCAM 子项目，不是当前 P2 训练来源 |
| `D:\Study\classification\VIT\models\VIT.py` | `8A2933E5631CAEDA69FA6B1DAFDAB00F26D11BDE91172467B8E92EC6F68159B3` | 活动的另一套 ViT 实现 | 非 `deit_p2`/`p2`/`p2Former` | 纯空间候选，无 `Attention_chan2` | 只命中通用 `return x, weights`，不生成 PSA | 非本次 A1 路径 | 未被 EXP-A1 使用 |
| `D:\Study\classification\BackgroundCAM\lib\models\vision_transformer.py` | `384783E5BA224D376173A45E80BF004D79FBD8B37594C43A7253F8B93309A08A` | 活动通用 ViT 基类 | 无 P2 工厂/主类/Block2 | 不适用 | 仅通用 attention 返回 | 通用 ViT head | `return x, weights` 字符串误命中；非 P2 候选 |
| `D:\Study\classification\TS-CAM\lib\models\vision_transformer.py` | `384783E5BA224D376173A45E80BF004D79FBD8B37594C43A7253F8B93309A08A` | 活动通用 ViT 基类 | 无 P2 工厂/主类/Block2 | 不适用 | 仅通用 attention 返回 | 通用 ViT head | 与上一文件内容/哈希相同；非 P2 候选 |
| `D:\Study\classification\CATR\vision_transformer.py` | `E719FB13238CADFD0A4EDF02A40F764649CAF8B16620EAD9AE8909F93E7E288A` | CATR 活动代码 | 无 P2 工厂/主类/Block2 | 不适用 | 仅通用 attention 返回 | CATR 路径 | `return x, weights` 字符串误命中；与 PPCAM/P2 无关 |

> 注：亮度测试文件的 SHA256 以本次实际读取为准；它只是历史候选，未进入任何 EXP-A1 证据链。`CATR\vision_transformer.py`、BackgroundCAM/TS-CAM 的通用 `vision_transformer.py` 只因常见的 `return x, weights` 等字符串命中，属于非 P2 实质候选。

### 1.2 入口、导出与适配文件

| 路径 | SHA256 | 作用 |
|---|---|---|
| `D:\Study\classification\VIT\models\__init__.py` | `FCFE769BEA3615DB6D7FFF0DE5E905EFECD3889222D28E29EBC1CF54FA7D71EB` | 导出 `deit_p2_base_patch16_224` 与 `deit_tscam_base_patch16_224` |
| `D:\Study\classification\VIT\1225最新的train.py` | `346A9A729EAF749B8CCD7537024746162F487C74D14889FABAF53D56576EFE7B` | 当前历史 PPCAM 训练入口之一，活动调用 `deit_p2_base_patch16_224` |
| `D:\Study\classification\VIT\train_vit.py` | `CE5F52FA71CE518E897C81D8C7778F2309D44B3D9ADFFCE30A9D7FE937FA737C` | 同时导入两个工厂，但活动模型调用为 `deit_p2_base_patch16_224` |
| `D:\Study\classification\codex\experiments\exp_a1_spatial_channel\code\model_ablation.py` | `3A59F7209B017279A9DCD0AADF049D72CC59C3240A779CDF2313660C881E3ED2` | EXP-A1 分类专用包装器；从当前 VIT 模块构造源模型，再构造 A0/A1 配对模型 |
| `D:\Study\classification\BackgroundCAM\lib\models\__init__.py` | `B66FD336BD3C5983BFD49131244C2B6B1CEB37AD491B9543E8F6437AE3E70DAD` | 导入 BackgroundCAM 子项目的模型注册项；不进入 EXP-A1 |
| `D:\Study\classification\TS-CAM\lib\models\__init__.py` | `B66FD336BD3C5983BFD49131244C2B6B1CEB37AD491B9543E8F6437AE3E70DAD` | 导入 TS-CAM 模型注册项，使 timm 工厂可见 |
| `D:\Study\classification\TS-CAM\train.py` | `31B5804242EBCF4923AB36D837CE6690C39F4DEDC85F51997CC62FE60726F3F5` | TS-CAM 训练入口；通过 timm `create_model` 使用活动 TS-CAM 工厂，不进入 EXP-A1 |
| `D:\Study\classification\TS-CAM\eval_loc.py` | `68E84EB96E24E5C54EE0B21782E6103382AA8719045E79F4EEA2235C4680A176` | 导入历史可视化模型文件执行定位；不是分类训练入口 |
| `D:\Study\classification\TS-CAM\vis.py` | `C082A3F124B4ED630FDC94BD0FE5AB3B8C5504EC3BBD4AE44C66C4EC8BC9FC88` | 导入历史可视化模型文件；不是 EXP-A1 入口 |
| `D:\Study\classification\TS-CAM\亮度测试代码\生成npy文件.py` | `1ED26DEC75449B6EA07A9B2E03DA7DE388331AF2D7A170177C60A1489FE187B8` | 亮度/NPY 辅助入口；只引用 TS-CAM 工厂名 |
| `D:\Study\classification\可以使用到论文里的结果\loc_tscam.py` | `F8B3611E1B0DA7B3CDEFD0DCD0171148B7457BA6A09F78004DFD63ED6EE0701F` | 同目录历史模型的定位入口；不是训练入口 |
| `D:\Study\classification\codex\experiments\pilot_39\code\smoke_worker.py` | `4B47C8B47420397F804EF2230EEECEF5ABF59214B54605D090C13E272AF9CFE9` | PILOT-39 独立定位适配器；引用当前 P2 工厂，但不属于 EXP-A1 |

### 1.3 非实现类全文命中清单

以下文件也至少命中一个指定检索串，但只属于配置、运行记录、日志或既有审计材料，因此模型工厂、主类、Block2 分支、分类头和 PSA 等字段均“不适用”；它们没有被误判为独立实现。此清单排除了本报告自身及二进制 `.git/index`：

- EXP-A1 配置/记录：`codex/experiments/exp_a1_spatial_channel/configs/exp_a1_common.json`、三个 `outputs/scheme_a_*/resolved_config.json`、`reports/EXP_A1_EXPERIMENT_CARD.md`。
- PILOT-39 记录：`outputs/full/20260716_180819_943329/checkpoint_load_report.json`、`outputs/smoke/20260716_171151_637784/checkpoint_load_report.json`。
- 用户迁移的规划材料：`codex实验规划/CODEX_AUDIT_ONLY_INSTRUCTION_V2.md`、`COMMENTED_EXPERIMENTS_VERIFIED.md`、`PAPER_CODE_MISMATCH_RISKS.md`、`PPCAM_CODE_STRUCTURE.md`。
- 既有审计材料：`审计报告/BASELINE_MANIFEST.md`、`CODE_STRUCTURE_AUDIT.md`、`DATASET_RUNTIME_CALL_CHAIN.md`、`MODEL_DATASET_MAPPING.csv`、`TRAINING_PIPELINE.md`、`VERIFIED_CODE_PAPER_MAPPING.md`。
- 原始材料恢复记录：`原始材料恢复搜索报告/CHECKPOINT_CANDIDATES.csv`、`CHECKPOINT_DATASET_MAPPING.csv`、`DATASET_CODE_REFERENCES.csv`、`RECOVERY_SEARCH_SUMMARY.md`、`RESULT_FILE_CANDIDATES.csv`。
- TS-CAM 历史日志：`TS-CAM/ckpt_cls/AuroraBinary/` 下 `CLS`、`p2`、`tscam`、`没有psam` 四个运行目录中的 `Log_*.txt`。

## 2. EXP-A1 实际使用代码

EXP-A1 正式输出目录为：

`D:\Study\classification\codex\experiments\exp_a1_spatial_channel\outputs\scheme_a_20260716_232118_140619`

### 2.1 固化证据

- `source_hashes_before.json` 将 `VIT/models/Deit.py` 固定为 SHA256 `92D595...C14DE`。
- resolved config 明确记录：`source_model_file=VIT/models/Deit.py`、`factory=deit_p2_base_patch16_224`、`pretrained=false`、`input_checkpoint=null`。
- 模型几何为：输入 440×440、灰度 1 通道、patch 22、embed_dim 512、depth 8、heads 8、类别数 2。
- run manifest、environment 和 A1 checkpoint provenance 均记录相同的 run id、配置哈希、数据清单哈希、canonical 初始化哈希及源码哈希。
- EXP-A1 没有加载旧 checkpoint；A0/A1 均来自本次 canonical 随机初始化，其中共享的 104 个 tensor 由同一初始化裁剪，保持 bitwise 一致。

### 2.2 实际调用链

```text
run_exp_a1.py
  -> build_canonical_state()
  -> build_original_p2()
  -> VIT.models.Deit.deit_p2_base_patch16_224(pretrained=False, num_classes=2)
  -> VIT.models.Deit.p2
  -> VIT.models.Deit.p2Former
  -> VIT.models.Deit.Block2 × 8
  -> wrap_source_model()
  -> P2ClassificationAblation
  -> ClassificationBlock2 × 8
  -> Conv2d classification head -> GAP -> logits
```

包装后的 A1 分类路径复用源模型的 patch embedding、tokens、positional embedding、spatial attention、channel attention、norm、MLP、卷积分类头和参数；它只将源代码中“训练/定位双返回接口”收窄为分类接口。

### 2.3 八个明确回答

1. 实际导入模块绝对路径：`D:\Study\classification\VIT\models\Deit.py`。
2. 实际模型工厂：`deit_p2_base_patch16_224`。
3. 实际源调用链：`deit_p2 -> p2 -> p2Former -> Block2×8`；随后进入独立分类包装器。
4. 实际 Block2 源码位于上述 `Deit.py`，文件 SHA256 为 `92D595...C14DE`；其训练分支归一化片段 SHA256 为 `38A76E769934030A7250D04649C88320F0D138D717612E31F5E76C38B6801A24`。
5. 是 deit_p2/p2/p2Former 来源链；运行时最终执行的是分类专用 `ClassificationBlock2` 包装层。
6. 未使用 deit_tscam 或 TSCAM 调用链。
7. 未执行任何被注释代码。
8. 源文件确实是当前“定位返回 SAF-only”的版本；但 EXP-A1 只执行分类包装路径，既不使用 SAF-only，也不使用 PSAM 定位返回。

## 3. 分类训练路径比较

### 3.1 当前 A1 与注释版完整 PSAM

比较对象：

- A：`VIT/models/Deit.py` 当前活动 `Block2` 与 `p2Former/p2` 分类路径；
- B：`TS-CAM/lib/models/deit.py` 前半段“p2模型 小论文代码”的注释版完整 PSAM `Block2` 与对应分类路径。

只去掉 B 的行首注释、统一类名后：

- Block2 训练分支逐行完全一致；两边归一化片段 SHA256 均为 `38A76E...1A24`。
- 从模型主体到 `if self.training: return x_logits` 的分类路径逐行完全一致；两边归一化片段 SHA256 均为 `1836BCE6F800178E7A159E7BDAD8DE0A72BBCD3C3E46814391AD5524AB49581E`。

两者共同分类计算为：

```text
patch_embed
-> 拼接 cls token
-> positional embedding + dropout
-> 8 × Block2:
     spatial attention(norm1(x))
     x1 = x + spatial_output
     cls 与 patch tokens 分离
     patch_channel = Attention_chan2(norm3(patch_tokens))
     x2 = concat(cls, patch_tokens + patch_channel)
     x = original_x + drop_path(x2)
     x = x + drop_path(MLP(norm2(x)))
-> final norm
-> 去除 cls，reshape 为 20×20 feature map
-> 3×3 convolutional classification head
-> GAP
-> logits
```

因此，在相同模型几何、参数、输入和训练模式下，二者分类输出与梯度数学等价。PSAM 差异发生在 `eval` 分支：

- 注释历史版：以 q2/k2 重构 PSA，最终 `cams = PSA × SAF`；
- 当前版：Block2 仍可重构 `new_weight`，但 `p2.forward` 最终 `cams = feature_map`，即 SAF-only，乘法行被注释。

**结论：PSAM 定位融合被注释/替换，不影响分类训练结果。** 该结论限定于现存源码的分类分支；它不能反向证明论文运行时一定使用了这份注释代码或相同工厂参数。

### 3.2 与活动 deit_tscam/TSCAM 的关系

`TS-CAM/lib/models/deit.py` 后半活动“没有psam块”版本的 Block2 分类公式仍属于相同的 Spatial+Channel 残差拓扑，但实际训练工厂和配置与 EXP-A1 不同：

- 输入：224×224 RGB，而非 440×440 灰度；
- patch/位置 token：活动 TS-CAM 工厂得到 101 tokens，而 EXP-A1 为 401 tokens；
- patch embedding shape：`[512,3,22,22]`，而 EXP-A1 为 `[512,1,22,22]`；
- TS-CAM 训练入口记录 `drop_path_rate=0.1`，EXP-A1 使用其冻结配置；
- eval 返回原始空间 attention，不执行完整 PSA 重构。

所以它与 EXP-A1 可判为同一 Block2 思路的另一运行配置，不能判为同一实际分类训练路径。

### 3.3 历史 P2 文件的可判定等级

| 候选 | 分类训练关系 | 判定 |
|---|---|---|
| `TS-CAM/lib/models/deit.py` 注释完整 PSAM 版 | 当前 A1 分类路径逐行一致；仅 eval 定位融合不同 | 训练阶段完全相同（在相同几何/参数前提下） |
| `TS-CAM/lib/models/deit.py` 活动无 PSAM 版 | Block2 分类公式同族，但工厂几何和训练配置不同 | 分类阶段实际运行配置存在差异 |
| 两个 `models_vit_tscam_和vis相关.py` | 包含完整 PSAM 风格结构，主要被定位脚本使用 | 结构高度相似；缺训练日志/工厂闭环，无法认定为论文训练源码 |
| `VIT/models/VIT.py` | 无通道分支的另一 ViT 实现 | 分类结构不同，未被 EXP-A1 使用 |

## 4. checkpoint 兼容性核对

本节只读取 checkpoint 容器元数据、`state_dict` 键名及 tensor shape，没有构造模型或执行 forward。

| checkpoint | SHA256 | keys | 层/通道键 | 关键 shape | 结论 |
|---|---|---:|---|---|---|
| EXP-A1 A1 best | `1A8F5EB8C392146620FCF4C82BA3FBB31326DE3C64C39113EADE7533BA59DEEE` | 152 | 8 层；`attn_chan` 32 keys；`norm3` 16 keys | pos `[1,401,512]`; patch `[512,1,22,22]`; head `[2,512,3,3]` | 有完整 EXP-A1 provenance，明确属于本次 A1 |
| `VIT/result/p2_440_22/model_best.pth` | `F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5` | 152 | 8 层；`attn_chan` 32；`norm3` 16 | 与 EXP-A1 A1 全部 key 集及 shape 完全相同 | 可证明同一 440 灰度 Block2 结构族；不能证明是论文最终 checkpoint |
| `VIT/result/调整前/p2/model_best.pth` | `BA9C896DEA5174E10CD8875CAA2DF0F4BFF98111664F9BC55DD6DA58EE2C1171` | 224 | 12 层；`attn_chan` 48；`norm3` 24 | pos `[1,197,768]`; patch `[768,3,16,16]`; head `[2,768,3,3]` | 12 层 RGB/16 patch 的旧 P2 结构族，不兼容 EXP-A1 几何 |
| `VIT/result/调整前/TSCAM/model_best.pth` | `7C81FD6D034036A6CC690F97993B2E5057DD58D1CD5EDFA0904F807C9606BEBB` | 152 | 12 层；无 `attn_chan`/`norm3` | pos `[1,197,768]`; patch `[768,3,16,16]`; head `[2,768,3,3]` | 标准空间 TSCAM 族，不是 A1 Block2 |
| `TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_p2/ckpt/model_best.pth` | `874AF56BF3EE21E42227CA1728757A55B24EF57490BA09864D052CFC38983BA1` | 224 | 12 层；含通道分支与 norm3 | 768/RGB/patch16/head2 | 与旧 12 层 P2 同族，不是 EXP-A1 几何 |
| `TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_tscam/ckpt/model_best.pth` | `668E8DD5C8EF5F7FA47E74858BA697FAE54C2AC7642C24675C192302104E9E5A` | 152 | 12 层；无通道分支 | 768/RGB/patch16/head2 | 标准空间 TSCAM 族 |
| `TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_CLS_SEED26_BS32_2025-12-17-12-18/ckpt/model_best.pth` | `E2A365079BBAEAEBBE08A2E61133E33AB524AF58CA2094D55BD899E52EA2A229` | 224 | 12 层；含通道分支与 norm3 | 768/RGB/patch16/head2 | 旧通道 Block2 结构族 |
| `TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_没有psam/ckpt/model_best.pth` | `FF1758BDA9F7C9E9CEE3D9953B16A2E1EA2EE8895F6F21A6ABA513599362E0D4` | 152 | 8 层；含通道分支与 norm3 | pos `[1,101,512]`; patch `[512,3,22,22]`; head `[2,512,3,3]` | 8 层 512 维同族，但 RGB/224 几何不同 |

`p2_440_22` 与 EXP-A1 A1 的 key 集完全相同，且没有 shape mismatch；这足以判定结构兼容。它的 checkpoint 元数据记录最佳准确率约 0.78356、epoch 95，配套日志显示最佳验证准确率 78.36%。项目中检出的 87.36 数字只存在于论文、计划或审计转录材料中，未找到能闭环到源码哈希、数据清单和 checkpoint 的原始训练/评价记录。

因此必须保持如下表述边界：

- 可以说：`p2_440_22` 和 EXP-A1 A1 属于同一个 440×440 灰度、8 层、512 维、带 `Attention_chan2/norm3` 的 state_dict 结构族。
- 不可以说：`p2_440_22` 确定就是论文最终 checkpoint，或 EXP-A1 确定复用了论文 87.36% 的最终代码。

## 5. 四项最终独立结论

### 5.1 EXP-A1 是否正确实现当前活动 A1 代码

**是，限定于分类路径。** 源文件、工厂、模型几何、源码 SHA256、配置、初始化及 checkpoint provenance 均闭环。EXP-A1 的分类包装器保留当前 A1 的 Spatial+Channel Block2 数学路径，不执行定位返回。

### 5.2 EXP-A1 是否使用了错误的当前文件或错误工厂

**否。** 实际文件是 `VIT/models/Deit.py`，工厂是 `deit_p2_base_patch16_224`。没有使用 `deit_tscam_base_patch16_224`、`TSCAM`、TS-CAM 子项目实现或被注释代码。

### 5.3 当前活动 A1 分类路径是否与注释版完整 PSAM 分类路径相同

**是。** 在相同几何、参数和训练模式前提下，两者训练分支及直至 logits 返回的分类路径逐行一致，数学等价。差异只在 eval 定位图返回：历史注释版为 `PSA × SAF`，当前源版为 SAF-only。该差异不影响分类训练输出和梯度。

### 5.4 是否有足够证据证明 EXP-A1 使用的就是旧论文 87.36% 对应代码

**否。** 现有证据只能建立“当前活动实现—历史注释实现—若干 checkpoint”的结构谱系，不能建立论文最终运行的来源闭环。缺失的核心证据包括：论文最终源码/commit 或源码哈希、论文最终 checkpoint、与论文数据划分一致的清单、原始训练日志及原始评价输出。已知 `p2_440_22` 的 78.36% 记录还与论文 87.36% 不一致。

## 6. 审计边界

- 本报告没有用“结构兼容”替代“论文身份确认”。
- 没有根据文件名、注释标题或论文表格推断 checkpoint 身份。
- 没有通过 forward 验证 checkpoint；所有兼容性判断仅基于键、shape、元数据和已有 EXP-A1 固化记录。
- 本报告不启动 EXP-B1、EXP-C1 或任何后续实验。
