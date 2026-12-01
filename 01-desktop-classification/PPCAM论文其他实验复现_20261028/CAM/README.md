# CAM复现实验

沿用已确认的5475训练／603验证清单，不重抽、不改图与标签。验证图来源关系保持。按已授权默认100轮、seed26、batch8、AdamW1e-4／WD.05／cosine、类加权CE和翻转／ColorJitter；训练前固定，不按结果调参。

旧CAM训练入口存在，但models/ResNetCAM.py丢失。这里根据其历史权重features.*和cam_conv.weight键恢复标准ResNet18特征＋1×1类别卷积＋GAP；CAM读出遵循作者公开线性加权公式。它是有来源的标准CAM重建，不冒称丢失的完整历史forward已找回。历史权重只用于CPU兼容性，不初始化正式训练。

CAM保留原输入224RGB／ImageNet归一化，PPCAM是440灰度；因此不是只改变方法模块的完全同配置因果对照，后续汇总必须保留该差异。无ImageNet预训练，seed26新初态。旧脚本20轮／batch128／Adam的设置没有偷偷照搬，当前统一训练预算的调整已明确写入protocol。

不算定位F1，不按参考框自动判定真假。保存每轮分类logits、CE、accuracy和完整状态，最终及选择权重各39图原始CAM、框及连续xyxy，语义由用户核查。AMP跳步单列、批次不重放，最多256跳步；8小时、4GiB、剩余磁盘20GiB，禁止自动恢复。
