# PILOT-39-SMOKE 执行报告

## 执行结论

状态：**success**。

- 正式运行时间戳：`20260716_171151_637784`；
- 处理图片：固定 3 张；
- backbone forward：每图 1 次，共 3 次；
- 训练：0 次；
- 完整 39 张推理：未运行；
- `outputs/full`：保持空；
- launcher 总耗时：9.107 秒；worker 耗时：6.498 秒；
- 正式 smoke 输出：109 个文件，11,949,694 bytes（约 11.40 MiB）。

首次启动曾在模型加载前因 Windows Git 不接受 `core.excludesFile=NUL` 而安全停止；当时没有创建时间戳输出，也没有加载 checkpoint。守卫改用 Git for Windows 可识别的 `/dev/null` 后，23 项单元测试重新全部通过，再执行了本次唯一正式三图 smoke。

## checkpoint 与模型

- checkpoint：`VIT/result/p2_440_22/model_best.pth`；
- SHA256：`F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5`；
- `strict=True`：通过；
- state_dict：152 keys；
- missing keys：0；
- unexpected keys：0；
- checkpoint 记录 epoch：95（zero-based，即第 96 个 epoch）；
- checkpoint 记录 best_acc：0.7835616438；
- 实际设备：`cuda:0`；
- 模型几何：440×440、patch22、1 channel、embed512、depth8、heads8、2 classes。

本次没有改 key、没有部分合并、没有 `strict=False` 回退。

## 类别输出

checkpoint 内类别顺序为 `['0','1']`，并已与 `data/Aurora-tscam调整后/train` 的 ImageFolder 目录排序交叉核验。项目审计语义按 `0=non_vortex`、`1=vortex` 记录。

| 图片 | logits `[class0,class1]` | pred_cls | 语义 |
|---|---:|---:|---|
| `N20031228G060010.jpg` | `[-0.526560, 1.125781]` | 1 | vortex |
| `N20080111G052920.jpg` | `[0.274921, 0.302129]` | 1 | vortex |
| `N20060303G040750.jpg` | `[-1.919733, 2.565052]` | 1 | vortex |

三图都预测为类别 1；本次没有实际触发非涡旋预测分支。代码仍固定使用 predicted-class 策略，绝不切换到 GT 类别。

## raw attention 与四图来源核验

三张图片均满足：

- raw Spatial Attention：8 层全部捕获成功，每层 shape `[1,8,401,401]`；
- PSA：8 层全部捕获成功，每层 shape `[1,1,401,401]`；
- 每层 shape、dtype、min、max、mean、SHA256 已记录；
- 完整 raw 401×401 矩阵未保存；
- 只保存聚合 SA 20×20、聚合 PSA 20×20、SAF 与四种最终 map；
- M0/M1/M2/M3 共享同一次 forward、同一 logits、同一 predicted-class SAF。

## 固定协议下的三图诊断结果

协议为：最终 map 各自 min-max、绝对阈值 `>=0.2`、8 邻域全部连通域、全部 GT、一对一匹配、IoU 严格 `>0.5`、未匹配预测计 FP、未匹配 GT 计 FN。

| map | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| M0 SAF only | 0 | 12 | 6 | 0.000000 | 0.000000 | 0.000000 |
| M1 Spatial Attention × SAF | 1 | 18 | 5 | 0.052632 | 0.166667 | 0.080000 |
| M2 PSA only | 3 | 14 | 3 | 0.176471 | 0.500000 | 0.260870 |
| M3 PSA × SAF | 2 | 13 | 4 | 0.133333 | 0.333333 | 0.190476 |

这些结果只证明三图流程能够按统一协议执行，并暴露固定阈值下的预测框行为。样本量仅 3 张，不应据此判断结构优劣、报告统计显著性或与论文 Table I/Table II 比较。

## 完整性结论

- 运行前后 Git 分支均为 `ppcam-experiment-expansion`；
- tracked 状态前后均精确等于用户授权的 6 个未暂存删除；
- `VIT/models/Deit.py` 无 diff，SHA256 前后一致；
- checkpoint、`data/Aurora/box.txt`、三张输入图 SHA256 前后一致；
- 本次 code/tests/spec 的路径、大小和 SHA256 前后一致；
- `artifact_manifest.json` 管理 108 个文件，独立复核未发现大小或 SHA256 不符；
- 没有写入 `outputs/full`，没有修改任何原始数据、checkpoint 或 VIT Python 文件；
- 唯一 stderr 信息是 Pillow 9.3 对旧 `Image.BILINEAR` 名称的弃用提示，不影响本次数值流程。

## 输出位置

正式输出位于：

`codex/experiments/pilot_39/outputs/smoke/20260716_171151_637784/`

主要文件：

- `SMOKE_REPORT.md`；
- `summary_metrics.csv`；
- `per_image_metrics.csv`；
- `checkpoint_load_report.json`；
- `class_mapping.json`；
- `worker_summary.json`；
- `git_status_before.txt`、`git_status_after.txt`；
- `input_hashes_before.json`、`input_hashes_after.json`；
- `artifact_manifest.json`、`run_status.json`；
- 每张图的聚合数组、四图 heatmap/mask/overlay、预测框与匹配 JSON。

本任务到此停止；未自动启动剩余 36 张或任何后续实验。
