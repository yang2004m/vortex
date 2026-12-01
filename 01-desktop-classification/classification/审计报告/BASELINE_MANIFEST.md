# Baseline 只读清单

> 本清单只确认本地资产存在性与可追溯程度，不代表已统一评价。未加载任何模型。

## 1. CAM / ResNet

- [代码确认] 分类 checkpoint：`result/aurora_resnet18/resnet_resnet18_aurora_20251212_173700_best.pth`，44,788,173 bytes，SHA256 `CD2A1EC8583EF2BC3012E45699C49A3AFE66771BA31BF00D92495C70E8D95922`。
- [代码确认] CAM checkpoint：`result/aurora_resnet_cam/resnet_cam_resnet18_aurora_20251212_180713_best.pth`，SHA256 `8EF6988362D9869723C838A51A2F42A1FB5CFD8A2E2B136EDC0E4F56EE37024B`。
- [代码确认] 日志分别报告 best val Acc=92.24% 与 91.60%，但使用的数据划分需与当前 PPCAM 数据审计一并考虑。
- [代码确认] `eval_loc_resnet.py` 使用 top_ratio=0.03、IoU=0.1、最大连通域、第一 GT 框，且现有效路径实际是 Grad-CAM wrapper。
- [风险] 当前脚本不能同时代表统一的“CAM/ResNet”与“Grad-CAM”；多框/FN 问题未修正。

## 2. B-CAM / BackgroundCAM

- [文件名或注释推测] 本地 `BackgroundCAM/` 被视为 B-CAM 候选；目录名不是论文方法映射的充分证据。
- [代码确认] checkpoint：`BackgroundCAM/ckpt_cls/AuroraBinary/backgroundcam_wsolsystem_resnet50_SEED26_BS32_2025-12-23-22-12/ckpt/model_best.pth`，95,372,145 bytes，SHA256 `7D011FF0645745FFC7DBF88EC9DA8D0C70304A53D27BF3A165C6D22E17076212`。
- [代码确认] 日志报告 train=4380、val=1095，best acc=59.54% @ epoch 32。
- [代码确认] 当前 `BackgroundCAM/eval_loc.py` 有效段只输出背景阈值连通域框/可视化，不读取 `box.txt`，不计算统一 P/R/F1；还使用独有 MIN_AREA=200。
- [风险] 目前不可直接纳入统一评价表。

## 3. TS-CAM

- [代码确认] checkpoint：`TS-CAM/ckpt_cls/AuroraBinary/deit_tscam_base_patch16_224_tscam/ckpt/model_best.pth`，343,303,505 bytes，SHA256 `668E8DD5C8EF5F7FA47E74858BA697FAE54C2AC7642C24675C192302104E9E5A`。
- [代码确认] 对应日志候选记录 224/RGB/ImageNet normalize、60 epochs；文件在 epoch 54 附近中断，已记录 best Acc@1=60.457，缺少正常结束记录。
- [代码确认] 当前 `TS-CAM/eval_loc.py` 会删除 checkpoint 的 `head.*` 并 `strict=False` 加载到另一个模型副本。
- [风险] 该入口会留下随机初始化分类头，且忽略多 GT 与 FN，不能作为统一 TS-CAM 评价入口。

## 4. CATR

- [代码确认] 存在两个候选：
  - `CATR/result/model_best.pth`，347,277,113 bytes，SHA256 `E924F4585848F6DD9028D52173454F8BCE2CF527884D60B2CE86FB0491475A68`；
  - `VIT/result/CATR/model_best.pth`，102,855,883 bytes，SHA256 `B018DE691359BC570C0C8F4090C8C33BECC4C46A98EB5F69A6DB192CDCAF9E51`。
- [代码确认] `VIT/eval_loc.py` 导入 440/22 CATR 工厂，但写死加载前一个 `CATR/result` checkpoint。
- [风险] 两个候选的训练来源和模型配置尚未建立日志闭环；未执行 strict load，不能选定论文 CATR checkpoint。
- [风险] `VIT/eval_loc.py` 同样只有第一 GT、FP-only mismatch、无 F1。

## 5. PPCAM

- [代码确认] 当前候选：`VIT/result/p2_440_22/model_best.pth`，136,440,785 bytes，SHA256 `F82099D596DD2F74B73EB4949AAE4602B195E83A7C0E47E4D920043AECE1C4E5`。
- [代码确认] 静态 152 个参数键及 shape 与当前 440/22/1ch/512/8 层模型完全匹配。
- [代码确认] 训练日志 best val Acc=78.36%，与论文 Acc=87.36 不一致。
- [风险] 没有可靠的当前 PPCAM 评价入口；主代码返回 SAF only，不是论文 PSA×SAF。

## 6. 统一评价状态

| 方法 | checkpoint 候选 | 冻结模型源码 | 统一多框评价 | 论文指标可追溯 | 当前状态 |
|---|---|---|---|---|---|
| CAM/ResNet | 有 | 部分 | 否 | 否 | [风险] 未就绪 |
| B-CAM | 有 | 部分 | 否 | 否 | [风险] 未就绪 |
| TS-CAM | 有 | 否 | 否 | 否 | [风险] 未就绪 |
| CATR | 两个冲突候选 | 否 | 否 | 否 | [风险] 未就绪 |
| PPCAM | 有 | 结构匹配 | 否 | 否 | [风险] P0-1 前置阻塞 |

