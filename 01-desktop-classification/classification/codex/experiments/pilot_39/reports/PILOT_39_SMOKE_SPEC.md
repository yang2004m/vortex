# PILOT-39-SMOKE 执行规格

## 范围

本任务只验证 3 张遗留定位图的四种 map 调用链，不训练、不处理其余 36 张图片、不与论文 Table I 或 Table II 比较。所有新文件限定在 `codex/experiments/pilot_39/`。

固定图片为：

1. `N20031228G060010.jpg`：1 个 GT；
2. `N20080111G052920.jpg`：2 个 GT；
3. `N20060303G040750.jpg`：3 个 GT。

## 四种 map 与单次 forward

每张图片只调用一次 `model.forward_features()`，同一次输出生成分类 logits、`pred_cls`、`SAF_all` 和预测类别的 SAF。类别选择使用逐 batch 的 `torch.gather`，输出严格为 `[B,1,20,20]`。

- M0：`ReLU(SAF_selected)`；
- M1：`ReLU(raw_SA × SAF_selected)`；
- M2：`ReLU(PSA)`；
- M3：`ReLU(PSA × SAF_selected)`。

raw SA 从 8 个 `Block2.attn` 捕获 q-k softmax 后、PSAM 调制前的 `[B,8,401,401]`；先对 heads 求均值，再对 layers 求和，取 class-to-patch 后还原为 20×20。PSA 取 8 层 PSAM 重构并已跨 head 平均的 `[B,1,401,401]`，对 layers 求和后取 class-to-patch。

四图在 20×20 完成组合与 ReLU，统一双线性上采样至 440×440，随后才各自独立 min-max。常量图定义为全零，不视为程序失败。若预测类别为非涡旋，仍使用预测类别 SAF，绝不切换为 GT 类别。

## checkpoint 与预处理

- checkpoint：`VIT/result/p2_440_22/model_best.pth`；
- 期望 SHA256：`F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5`；
- 模型：440×440、patch 22、灰度 1 通道、embed 512、depth 8、heads 8、2 类；
- 只允许原始 `checkpoint['model']` 以 `strict=True` 加载；不改 key、不部分合并、不回退 `strict=False`；
- 预处理：PIL `L`、Resize(440,440, bilinear)、ToTensor 等价缩放、Normalize([0.5],[0.5])；batch size=1，`eval()`、`torch.no_grad()`。

类别编号优先读取 checkpoint 内 `classes`，并与 `data/Aurora-tscam调整后/train` 的 ImageFolder 排序交叉核验；输出保存 logits、pred_cls、class_to_idx、id_to_name 和语义说明。

## 固定定位协议

- 每张最终 map 独立 min-max；
- absolute threshold：像素值 `>=0.2`；
- 8 邻域 connected components；保留全部面积至少 1 像素的分量；
- 每个分量生成 tight rectangle，坐标为 `[x1,y1,x2_exclusive,y2_exclusive]`；
- 读取每行全部 `4k` GT 坐标，保持 GT 原始顺序；
- IoU 使用连续坐标且不加 1，只有 `IoU>0.5` 才可匹配；
- 一对一匹配依次最大化匹配数、最大化总 IoU；仍并列时按预测框坐标、稳定 component ID 和 GT 原始顺序显式 tie-break；
- 未匹配预测计 FP，未匹配 GT 计 FN，输出 TP/FP/FN/P/R/F1。

## raw attention 保存

不保存完整 raw 401×401 矩阵。每张图保存聚合 SA 20×20、聚合 PSA 20×20，以及每层 raw SA/PSA 的 shape、dtype、min、max、mean、SHA256 和捕获状态。正式输出完成后不自动删除。

## 完整性与停止条件

launcher 在 smoke 时间戳目录保存 `git_status_before.txt`、`git_status_after.txt`、`input_hashes_before.json`、`input_hashes_after.json`。至少核验 `VIT/models/Deit.py`、checkpoint、`data/Aurora/box.txt` 和三图，并同时冻结本次 code/tests/spec。

只允许分支 `ppcam-experiment-expansion`，tracked 状态必须精确等于用户授权的 6 个未暂存删除；任何额外 tracked 修改、输入哈希变化、strict 加载失败、层数/shape/capture 异常、NaN/Inf、图片或 GT 数不符、向 `outputs/full` 写入、写出 pilot 根目录或依赖需要下载，均立即停止并保留已生成诊断记录。

Python 3.7 运行使用 `-B` 和 `PYTHONDONTWRITEBYTECODE=1`；TEMP/TMP、Matplotlib、Torch、CUDA 等缓存全部重定向到 `temporary/`。

## 拟运行命令

单元测试：

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
& 'D:\anaconda\envs\torch\python.exe' -B -m unittest discover -s 'D:\Study\classification\codex\experiments\pilot_39\tests' -p 'test_*.py' -v
```

三图 smoke：

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
& 'D:\anaconda\envs\torch\python.exe' -B 'D:\Study\classification\codex\experiments\pilot_39\code\run_pilot_39_smoke.py'
```

## 成功标准与预算

成功要求：单元测试全部通过；checkpoint `strict=True` 零 missing/unexpected；每图恰好一次 forward；8 层 raw SA 和 8 层 PSA 全捕获；四图均完成 min-max、阈值、多连通域、多 GT 确定性匹配；三图即使出现非涡旋预测仍完成；运行前后输入哈希一致；没有新增未知 tracked 修改；`outputs/full` 保持空。

预计运行 2—10 分钟，取决于 CUDA 是否可用；正式输出预计 20—60 MB，含临时缓存峰值低于约 80 MB。训练次数固定为 0。
