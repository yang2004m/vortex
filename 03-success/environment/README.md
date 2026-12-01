# classification 运行环境

本目录保存安装配置、启动脚本和实际验证结果。训练/验证划分、数据、历史权重和原始代码不在本次环境安装的修改范围内。

## 位置与版本

- 独立 Conda 环境：`D:\CodexEnvs\classification`
- Python 解释器：`D:\CodexEnvs\classification\python.exe`
- 下载与临时缓存：`D:\CodexEnvs\cache`
- Python 3.10、PyTorch 2.5.1 CUDA 12.4、torchvision 0.20.1、timm 0.6.13。
- NumPy 使用 1.23.5，以兼容旧可视化代码中的 `np.int` 等写法。
- PyTorch 与 torchvision 安装组合来自 https://pytorch.org/get-started/previous-versions/ 。运行所需 CUDA 库随 PyTorch wheel 安装，无须另装完整 CUDA Toolkit。
- 其余直接依赖见 `requirements.txt`，实际安装版本将在成功验证后记录于 `installed-packages.txt`。

旧实验使用 Python 3.7 / PyTorch 1.10，当前环境用于运行现有代码，不宣称与旧实验数值完全一致。旧脚本里的 `D:\Study\...` 数据路径和缺失源模块需在以后运行具体实验时处理。

## 使用

在项目根目录打开 PowerShell：

```powershell
& .\environment\Run-Python.ps1 --version
& .\environment\Run-Python.ps1 .\environment\verify_environment.py
& .\environment\Run-Python.ps1 -m pip check
```

在 PyCharm / VS Code 中，选择现有解释器 `D:\CodexEnvs\classification\python.exe`。

直接使用完整路径也可以：

```powershell
& 'D:\CodexEnvs\classification\python.exe' --version
```

## 重装

```powershell
& .\environment\Install-Environment.ps1
```

安装脚本只创建/更新上述独立环境，不清理其他环境或用户文件。

当前代理偶尔返回截断的下载内容。`download_verified_wheel.py` 支持大包分段续传并验证官方 SHA-256；`pip_verified_downloads.py` 为 pip 增加响应长度与哈希检查、失败重试和已验证文件缓存。pip 原有的依赖与包哈希校验保留。

## 验证范围

`verify_environment.py` 检查依赖导入、CUDA 矩阵乘法、torchvision CUDA NMS、OpenCV 连通域、PPCAM 随机输入前向和合成反向传播、BackgroundCAM 模块导入以及定位匹配辅助函数。验证不读取训练/验证图像或 checkpoint，不更新权重、不启动实验训练。

以 `verification.json` 的 `status` 和实际命令退出码判断验证是否通过。
