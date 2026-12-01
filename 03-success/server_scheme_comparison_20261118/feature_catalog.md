# 图像特征本地索引

全部文件已下载，并与远程SHA256逐文件核对。主文件包含1060张原图和1260个patch，共2320项。

| 特征文件 | 内容 | 数组维度 | 行索引 |
|---|---|---|---|
| [all_2320_image_features.npz](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/all_2320_image_features.npz) | 1060 original frames plus 1260 patches | image: [2320, 2048]；mixed: [2320, 2048] | [all_2320_feature_rows.json](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/all_2320_feature_rows.json) |
| [full_image_features.npz](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/full_image_features.npz) | 1060 original-frame features | image: [1060, 2048]；mixed: [1060, 2048] | [all_2320_feature_rows.json](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/all_2320_feature_rows.json) |
| [embedding_features.npz](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/embedding_features.npz) | 1260 patch image/mixed/caption/reference vectors | image: [1260, 2048]；mixed: [1260, 2048]；caption: [1260, 2048]；reference: [1260, 2048] | [dataset.json](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/dataset.json) |
| [instruct_features.npz](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/instruct_features.npz) | 1260 patch Instruct visual-token means in five layers plus prompt-end features | end: [1260, 4096]；layer_3: [1260, 4096]；layer_9: [1260, 4096]；layer_18: [1260, 4096]；layer_27: [1260, 4096]；layer_35: [1260, 4096] | [dataset.json](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/dataset.json) |
| [search_base_features.npz](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/search_base_features.npz) | All fixed-window candidate image features; owners indexes search_manifest.json | emb: [14162, 2048] | [search_manifest.json](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/search_manifest.json) |
| [search_action_features.npz](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/search_action_features.npz) | Zoom/context action image features | emb: [1280, 2048] | [search_actions.json](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/search_actions.json) |
| [relation_view_features.npz](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/relation_view_features.npz) | 96 cases: five image views and two relation texts | vectors: [672, 2048] | [relation_feature_rows.json](D:/success/server_scheme_comparison_20261118/remote_results/new_probes/relation_feature_rows.json) |

主文件字段：`ids` 为样本ID，`kind` 区分 `full` 与 `patch`；`image` 为仅图像向量，`mixed` 为图像与其Instruct描述联合编码的向量。两种向量均为2048维、float32并经过L2归一化。

`instruct_features.npz` 保存1260个patch的8B视觉Token均值：第3、9、18、27、35层，各4096维；`end` 为多模态提示末端状态。这些隐藏特征未作L2归一化。

读取示例：

```python
import numpy as np
features = np.load(r"D:\success\server_scheme_comparison_20261118\remote_results\new_probes\all_2320_image_features.npz", allow_pickle=False)
print(features["image"].shape)  # (2320, 2048)
print(features["ids"][0], features["kind"][0])
image_vectors = features["image"]
mixed_vectors = features["mixed"]
```
