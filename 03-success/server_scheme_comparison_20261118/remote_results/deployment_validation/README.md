# Qwen 云服务器部署

目标模型：Qwen3-VL-8B-Instruct、Qwen3-VL-Embedding-2B，BF16。

已安装并通过 GPU 推理验证。实际环境：Python 3.12.3、PyTorch 2.7.1+cu126、Torchvision 0.22.1、Transformers 4.57.6；独立 venv，不继承系统 site-packages。`pip check` 通过。

验证使用已有极光裁剪 V1.png：Instruct 中文图像描述成功，显存峰值 16.365 GiB；Embedding 对图像、文本、图文混合输入分别输出 2048 维向量，显存峰值 3.980 GiB。显存数值仅代表本次小图测试，不能视为任意分辨率或批量下的上限。

远端目录：`/root/autodl-tmp/qwen`。

```bash
source /root/autodl-tmp/qwen/venv/bin/activate
cd /root/autodl-tmp/qwen
python smoke_test.py --mode instruct --image /absolute/path/image.png
python smoke_test.py --mode embedding --image /absolute/path/image.png --text '极光亮带在局部回折'
```

两个命令分别加载模型、运行后退出，适合单卡阶段式实验。Embedding 测试分别编码图像、文本、图文混合输入；图文余弦由前两个独立向量计算。模型本地路径分别为 `models/Qwen3-VL-8B-Instruct` 和 `models/Qwen3-VL-Embedding-2B`。

安装、下载和验证结果保存在远端 `install.log`、`download.log`、`instruct_test.json`、`embedding_test.json`。`requirements.lock.txt` 保存实际安装的依赖版本。

最终成功的环境安装脚本为 `isolated_env.sh`，日志为 `isolated_environment_final.log`；早期安装日志保留用于排查。官方 Embedding 实现在模型目录 `scripts/qwen3_vl_embedding.py`。目前使用 SDPA，无需 FlashAttention；未启动常驻 HTTP 服务。

本目录不保存 SSH 密码。`remote.py` 从临时环境变量 `QWEN_SSH_PASSWORD` 读取连接密码。
