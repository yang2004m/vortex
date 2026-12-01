# Qwen 本地模型与 Python 环境

本文件夹整理自本机已有资源，原文件保留。

- `models/Qwen3-VL-4B/`：图像问答与文本生成权重。
- `models/Qwen3-VL-Embedding-2B/`：图像、文本向量权重及配套编码脚本。
- `python/`：Python 3.10 运行时及依赖，`overlay/` 保存原 venv 的优先依赖。
- `examples/`：两个模型的调用示例、共用加载函数与样图。
- `requirements.lock.txt`：整理后环境实际安装版本。
- `environment_check.json`：环境、CUDA 与模型配置检查结果。

## 运行

在此文件夹打开 PowerShell：

```powershell
.\python.bat --version
.\python.bat check_environment.py
.\python.bat examples\instruct_demo.py --image examples\samples\sample_N0001.png --prompt "用中文简短描述图片" --max-new-tokens 32
.\python.bat examples\embedding_demo.py --image examples\samples\sample_N0001.png
```

两个模型共用同一个 Python 环境。请通过 `python.bat` 调用，它会设置 DLL 搜索路径及离线模型加载。安装依赖用 `python.bat -m pip`。复制来的 `Scripts/` 下旧入口可能保留历史路径，因此不用其中的 pip.exe 或激活脚本。

当前机器为 RTX 2060 6 GB，示例默认分别使用 4-bit 和 8-bit 加载。两个命令分别运行、退出释放显存。依赖包含 CUDA 运行库；其他电脑仍需兼容 NVIDIA 驱动。

这是本机 Windows 环境的完整文件副本，未作为跨操作系统安装包验证。模型未重新下载；环境检查与实际推理结果以本目录的 JSON 记录为准。

`assemble.ps1` 是本次整理记录，包含原始绝对路径；正常使用不需要执行。

## 本机验证记录

- 模型共 28 个文件已与原始目录逐一进行 SHA-256 比对，并检查 safetensors 数据边界：通过，详见 `model_manifest.json`。
- Python 3.10.22、PyTorch 2.5.1+cu124、Transformers 4.57.1；关键依赖均来自本文件夹。
- `pip check`：No broken requirements found。
- CUDA 矩阵运算及两个模型的离线配置、处理器加载：通过。
- `instruct_test.json`、`embedding_test.json` 保存实际推理输出。本次图像问答限制生成 24 token，仅验证推理流程，不代表回答质量评估。

也可以双击 `check.bat` 检查环境、`run_instruct.bat` 运行看图问答、`run_embedding.bat` 运行向量示例。
