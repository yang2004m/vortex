# Reproducible_Code — AuroraAlign

快照内容：configs/、src/、xperiments/、	ests/、README.md、equirements.txt。

环境：Python 3.10 / torch 2.5.1+cu124 / transformers 4.57.1 / scikit-learn / scipy /
pandas / numpy / matplotlib / PyYAML / Pillow / qwen-vl-utils 0.0.14。
Qwen3-VL-Embedding-2B 权重路径见 configs/model.yaml。

运行（Windows PowerShell）：

    $env:PYTHONPATH = "D:\success\AuroraAlign\src;D:\success\GeoAurora-VL-v2\src"
    & D:\success\.venv\Scripts\python.exe experiments\run_all.py --list
    & D:\success\.venv\Scripts\python.exe experiments\run_all.py

数据依赖（不随代码附带）：ASI 图像、150 个标注框、204 张负样本图，
以及 data/cached_embeddings/ 下的冻结 Qwen embedding 缓存。
