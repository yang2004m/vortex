# Qwen3-VL-Embedding 独立定位实验

按 [`../方案V1.md`](../方案V1.md)（冻结版规格）实现。架构图：[`figures/架构图_V1.png`](figures/架构图_V1.png)。

## 现状（2026-11-11）

| 层级 | 内容 | 状态 |
|---|---|---|
| L0 | 坐标/EXIF/窗口/匹配/评分/校准/缓存键 | **完成** |
| L1 | 桩编码器全链路：①→⑧ 流水线、缓存复用、失败不转空预测、分区守卫 | **完成，89 项测试通过** |
| L2 | 真模型 smoke-test + 显存探针 | 待做 |
| L3 | 阶段A 已知区域诊断 | 待做 |
| L4 | 阶段B 核心搜索 Z1–Z7 | 待做 |
| L5 | 报告与 bootstrap | 待做 |

**本轮冻结全部参数，优化更新恒为 0；不训练、不微调。** 阶段C 的 LoRA 需另行授权（见方案 V1 §12）。

## 目录

```text
figures/架构图_V1.png        唯一正式架构图（由 tools/draw_architecture.py 生成）
tools/draw_architecture.py   架构图生成器
tools/fetch_model.py         按固定 revision 下载权重并封存 SHA
src/geo.py                   坐标校验、EXIF 方向、上下文扩展、整数裁剪、IoU
src/candidates.py            4 尺度固定窗口 + 整图；局部几何细化（Z5）
src/metrics.py               一对一匹配、P/R/F1、空输出率、负图误检、覆盖率
src/scoring.py               FP32 L2 归一化、组分均值、a/d/m、单框解码（Z1/Z2）
src/calibration.py           单/双阈值网格、F1 选择与平分规则
src/cachekey.py              区域/文本缓存键、预处理指纹、模型戳
src/encoder.py               Encoder 协议、确定性桩、EmbeddingStore
src/pipeline.py              ①→⑧ 流水线、单图失败隔离、分区守卫
tests/                       89 项 pytest（全部手算可验算）
_models/                     权重下载目录（含 model_stamp.json）
_pylibs/                     （待建）隔离安装的 transformers 等依赖
```

## 运行测试

```powershell
# base 环境有 pytest
C:\Users\DeepLearningGroup\anaconda3\python.exe -m pytest Qwen3_VL_Embedding_实验_20261111

# 实验环境（无 pytest）只做导入/数值检查
D:\CodexEnvs\classification\python.exe -c "import sys; sys.path.insert(0,'Qwen3_VL_Embedding_实验_20261111'); import src.pipeline"
```

## 两套解释器

- **算力**：`D:\CodexEnvs\classification\python.exe`（3.10.22，torch 2.5.1+cu124，CUDA 可用）。
- **测试**：base anaconda（3.12.7，有 pytest / numpy / Pillow）。
- 核心模块只依赖 numpy + Pillow，两边都能导入。

## 沙箱注意事项

- `pytest` 的 `tmp_path` 与 `tempfile.mkdtemp` 以 0o700 建目录，在 Windows 受限令牌下不可读写不可删；
  测试统一用 `tests/conftest.py` 的 `workdir` fixture。
- 项目根曾遗留空目录 `.pytest_tmp`（首次运行产生，当前令牌无法删除），可手动删。
- 配置文件（`pytest.ini` 等）保持纯 ASCII：`iniconfig` 按本地编码读取，中文会报 UnicodeDecodeError。

## 禁止事项

不训练/不微调/不改旧权重与旧标注；不用测试集调阈值；不把桩编码器结果当科学结论；
不把 `status=error` 混算成"空预测"。
