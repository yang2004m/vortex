# 五视图二分类对照实验

本目录保存独立的实验入口和代码快照。实验分为“同一观测时刻内随机分配处理版本”和“所有图片全局随机”两组。两个分类头各用自己的训练集拟合，五视图定位后端及候选排序共用。完整方法、输入输出和数据口径见[实验协议](实验协议.md)。

## 目录中有什么

| 内容 | 用途 |
|---|---|
| `code/aurora_qwen` | 本轮使用的数据、模型接口、切窗与评估代码 |
| `run.py` | Windows 本地入口，默认读取上一级原项目的模型配置 |
| `summarize.py` | 复核共同测试集合、统计组间差值和按日期配对区间 |
| `results` | 正式运行回收后的划分审计、逐帧预测、分类头和汇总 |

权重和标注图像复用原项目目录。云端正式运行路径为 `/hy-tmp/aurora_runtime/five-view-split-bf16-20261130`。Instruct 用原生 BF16 提取整图向量，冻结权重。对照实验启用现有 DINO 底模，保持两组的检测候选完全一致。

## 只核对清单

在工作区根目录，用已有的 Python 运行审计。审计只需要 NumPy 与 Pillow。

```powershell
python '.\五视图二分类对照实验\run.py' '.\data_last\split.jsonl' '.\随机图片划分_seed43\split.jsonl' '.\五视图二分类对照实验\local-check' --audit-only
```

## 查看正式任务

在云端查看日志：

```bash
tail -f /hy-tmp/aurora_runtime/five-view-split-bf16-20261130/run.log
```

任务结束后，`run.exit` 为 0 代表完整流程成功。结果程序读取两组的验证及测试 JSONL 和对应的汇总，再生成 Markdown 报告。

```powershell
python '.\五视图二分类对照实验\summarize.py' '.\五视图二分类对照实验\results' '.\五视图二分类对照实验\实验结果.md'
```
