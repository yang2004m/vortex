# EVALUATION_SCRIPT_CANDIDATES.md — 评价脚本文档

## 版本信息

- 搜索日期：2026-07-16
- 性质：只读文件搜索

---

## 1. 分类评价脚本

### 1.1 VIT/1225最新的train.py

- **路径**：`D:\Study\classification\VIT\1225最新的train.py`
- **功能**：PPCAM主训练入口
- **评价指标**：分类准确率（Acc）、train/val loss
- **输出**：每epoch的train_loss, val_loss, acc
- **关联日志**：`VIT/result/p2_440_22/trainlog.txt`
- **状态**：[代码确认] 代码存在于项目中

### 1.2 TS-CAM/main.py

- **路径**：`D:\Study\TS-CAM\main.py`
- **功能**：TS-CAM训练主脚本
- **评价指标**：分类Acc、定位Precision、Recall、F1
- **输出格式**：`epoch:N,train_loss:X,val_loss:Y,acc:Z,precise:P,recall:R,not_find:N`
- **关联日志**：`D:\Study\TS-CAM\train_log.txt`
- **状态**：[代码确认]

### 1.3 train_resnet18.py

- **路径**：`D:\Study\classification\train_resnet18.py`
- **功能**：ResNet18分类训练
- **状态**：[代码确认]

### 1.4 train_vit.py

- **路径**：`D:\Study\classification\train_vit.py`
- **功能**：ViT分类训练
- **状态**：[代码确认]

---

## 2. 定位评价脚本

### 2.1 eval_loc_resnet.py (Grad-CAM)

- **路径**：`D:\Study\classification\eval_loc_resnet.py`
- **功能**：ResNet18 + Grad-CAM定位评估
- **配置参数**：
  - `TOP_RATIO = 0.03`
  - `IOU_THR = 0.1`
  - `IMG_SIZE = 224`
- **输入**：
  - Checkpoint: `result/aurora_resnet_cam/resnet_cam_resnet18_aurora_20251212_180713_best.pth`
  - 图片目录: `data/Aurora/loc_test`
  - 标注文件: `data/Aurora/box.txt`
- **输出**：CAM可视化 + 定位指标日志
- **关联日志**：`a_correct_result/resnet_cam_0.03_0.1_2025_12_16/log.txt`
- **状态**：[代码确认]

### 2.2 TS-CAM/eval_loc.py

- **路径**：`D:\Study\classification\TS-CAM\eval_loc.py`
- **功能**：TS-CAM/ViT定位评估
- **关联日志**：
  - `a_correct_result/vit_p2_0.03_0.1_2025_12_17/log.txt`
  - `a_correct_result/vit_tscam_0.03_0.1_2025_12_16/log.txt`
- **状态**：[代码确认] 需确认是否加载CATR模型兼容问题

### 2.3 TS-CAM/test.py

- **路径**：`D:\Study\TS-CAM\test.py`
- **功能**：测试/推理脚本
- **状态**：[文件名推测] 需核实内容

### 2.4 TS-CAM/predict.py

- **路径**：`D:\Study\TS-CAM\predict.py`
- **功能**：单张预测脚本
- **状态**：[文件名推测]

### 2.5 TS-CAM-master/experiment.py

- **路径**：`D:\Study\TS-CAM-master\experiment.py`
- **功能**：TS-CAM-master主实验脚本
- **关键import**：
  - `from cams import evaluate_cls_loc` — 定位评估核心函数
  - `from core.engine import ... accuracy, list2acc` — 分类准确率计算
- **状态**：[代码确认]

### 2.6 TS-CAM-master/lib/cams.py

- **路径**：`D:\Study\TS-CAM-master\lib\cams.py`
- **功能**：CAM计算和定位评估核心模块
- **导出**：`evaluate_cls_loc` 函数
- **状态**：[代码确认]

### 2.7 TS-CAM-master/lib/cams_deit.py

- **路径**：`D:\Study\TS-CAM-master\lib\cams_deit.py`
- **功能**：DeiT架构专用CAM计算
- **状态**：[代码确认]

---

## 3. 数据处理与辅助脚本

### 3.1 TS-CAM/data2025/classify_images.py

- **路径**：`D:\Study\TS-CAM\data2025\classify_images.py`
- **功能**：图像分类/整理脚本
- **状态**：[文件名推测]

### 3.2 TS-CAM/输入一张照片得到结果.py

- **路径**：`D:\Study\TS-CAM\输入一张照片得到结果.py`
- **功能**：单张图像推理脚本
- **状态**：[文件名推测]

### 3.3 TS-CAM/消融/去除.py

- **路径**：`D:\Study\TS-CAM\消融\去除.py`
- **功能**：消融实验脚本（去除特定组件）
- **状态**：[文件名推测]

### 3.4 via_resnet18.py

- **路径**：`D:\Study\classification\via_resnet18.py`
- **功能**：ResNet18推理脚本
- **状态**：[代码确认]

### 3.5 test数据集的01.py

- **路径**：`D:\Study\classification\test数据集的01.py`
- **功能**：测试数据集脚本
- **状态**：[文件名推测]

---

## 4. 定位评价关键参数（从代码中提取）

| 参数 | eval_loc_resnet.py | 论文预期 |
|------|-------------------|---------|
| TOP_RATIO | 0.03 | 待确认 |
| IOU_THR | 0.1 | 待确认 |
| 阈值类型 | top_ratio | absolute threshold? |
| Circle mask | 未提及 | 待确认 |
| 连通域处理 | 未提及 | 待确认 |
| 最小面积过滤 | 未提及 | 待确认 |

---

## 5. 缺失项

以下评价相关文件**尚未找到**：

- [ ] 论文正式使用的完整定位评价脚本（一次性输出Table I/II所有指标）
- [ ] 多框匹配（multi-box matching）的具体实现
- [ ] 定位评价的逐图结果导出脚本
- [ ] Paper evaluation protocol的统一入口脚本（如实验计划P0-3所述）
- [ ] F1/Precision/Recall的汇总统计脚本

---

## 6. 结论标记

- [代码确认]：已通过文件内容确认
- [文件名推测]：仅根据文件名推测功能，需核实内容
- [需要人工确认]：需人工查看确认
