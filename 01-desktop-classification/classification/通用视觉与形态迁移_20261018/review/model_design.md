# 模型设计与接口（实现版本）

本实验建立独立定位模型，不修改原 PPCAM 模型与数据。目标是检验通用视觉特征、显式几何监督和真实极光域适配的增量贡献；不预设任何训练方式一定改善真实定位。

## 相同结构、不同训练任务

所有实验臂使用完全相同的 `GeometryDetector`：

1. 官方 DINOv2 ViT-S/14 通用视觉编码器，严格载入固定公开权重并保持冻结、eval、FP32。输入是 224×224 的 RGB `[0,1]` 图像，模型内部采用 ImageNet 均值方差；patch token 为 16×16×384。官方 checkpoint 的位置嵌入以原始 518 配置构建，运行时按官方方式插值。
2. 可训练的三级卷积细节支路，依次保留 112、56、28 网格；GroupNorm 不依赖微批样本数。
3. 小型多尺度解码器融合 28 网格上的 DINO 特征与细节，再恢复到 56 网格。每个输出单元相当于输入 4×4 像素。
4. 弧线概率头与双角无向切线头。切线编码为 `(cos(2θ),sin(2θ))`，因此 θ 与 θ+π 表示同一条无向线。不能把这两个通道解释为有向光流、旋转方向或物理速度。
5. 预测几何经可训练卷积与解码特征融合后，输出框中心、宽高与单元内偏移。训练与使用时均只馈入模型自己的几何预测，不馈入几何真值。
6. 灰度重建头支持掩码图像恢复。此任务更新细节支路、DINO 适配卷积和解码器，不更新被冻结的 DINO；因此称为“小型分支的域适配”，不是完整视觉基础模型再预训练。重建学习到形态还是曝光捷径，需由独立定位及干预诊断判断。

实测总参数 22,644,777，其中可训练 588,201。第一版不额外引入 CLIP、时序、图网络或旋转等变模块。

## 输出约定

输入 `images`: `[B,3,224,224]`，非空、有限浮点、值域 `[0,1]`。

| 字段 | 形状 | 含义 |
|---|---|---|
| `center_logits` | B×1×56×56 | 目标**框中心**的绝对 logit；不是物理涡心 |
| `wh` | B×2×56×56 | 非负框宽高，单位为 224 输入图像素 |
| `offset` | B×2×56×56 | sigmoid 单元内 x/y 偏移，范围 [0,1] |
| `curve_logits` | B×1×56×56 | 弧线位置 logit |
| `tangent` | B×2×56×56 | 归一化双角无向方向 |
| `reconstruction` | B×1×56×56 | sigmoid 灰度恢复结果 |

框采用连续 `xyxy` 坐标、无 `+1` 面积定义；目标中心为框中点。`detection_targets` 若发现两个框中心落入同一 56 网格单元，抛出包含图号与框号的 `TargetCollisionError`，不静默丢框。合成生成器可以拒绝并重采样此例；真实标注若出现冲突，应显式调查，而不是以重采样名义排除难例。

## 训练损失

- 目标中心：CenterNet 式 focal loss，正中心为 1，高斯邻域降低负位置惩罚。使用稳定 log-sigmoid。
- 宽高：只在标注中心单元取样，像素宽高除以 224 后用 L1，权重 10。
- 偏移：只在中心取样，Smooth L1，权重 1。
- 几何（可关闭）：弧线 BCE 分别按真实前景/背景数归一再平均；双角方向采用有效位置上的 `1-dot`。没有有效方向的图不凭空制造监督。
- 域适配：仅遮蔽区域上的灰度 L1，按真实遮蔽面积归一。掩码需在模型输入前施加；目标为未遮蔽干净图。没有掩码时抛错。

`supervised_loss(outputs,batch,geometry_weight=...)` 中 `batch` 至少含 `boxes`；启用几何时还须含 `curve`、`tangent`、`tangent_valid`。无框图与无有效方向图均有有限且明确的损失。

### 有效 batch 与 microbatch

对象数、弧线前景数和方向有效数会随图变化。简单平均各 microbatch 已归一损失会改变目标。实现提供：

```python
normalizers = loss_normalizers(full_batch, geometry_weight=weight)
optimizer.zero_grad(set_to_none=True)
for micro_batch in split_batch(full_batch):
    micro_batch['loss_normalizers'] = normalizers
    loss, metrics = supervised_loss(model(micro_batch['image']), micro_batch, weight)
    loss.backward()  # 所有 micro 的 loss 相加；不要再除 micro 数
optimizer.step()
```

掩码恢复同理，将完整有效 batch 在 56 网格上的掩码面积总和传给各 micro 的 `masked_reconstruction_loss(...,normalizer=...)`。若不提供显式总计数，函数按本次完整调用归一。

## 解码与评估

`decode_detections(outputs,size=224,score_threshold=.3,topk=10,nms_iou=.3)`：

1. 对中心 logit 做绝对 sigmoid，取 3×3 局部峰。
2. 固定置信阈值与 top-k，使用偏移及宽高恢复连续框。
3. 裁到图内、排除退化框、按固定 IoU 做 NMS。
4. 返回每张图的 `list[dict(x1,y1,x2,y2,score)]`。可合法返回零个框。

不使用每图 min-max，也不因为“图中最高分”就强制输出一个目标。`size` 指定目标原图方形边长，解码会按 224 比例统一缩放。阈值与 NMS 是协议参数，不得在最终留出图上择优。

## 短验收记录

`checks/model_smoke.py` 在 CPU 上实跑，通过 `checks/model_acceptance.json`：

- 两目标连续坐标从真值编码到解码精确回环，空图为零预测。
- 低置信但非恒定热图不会被 min-max 放大为目标。
- 同格冲突有显式错误；全负图、全无效方向均有限。
- 对象/方向有效数不等、包含空图的 microbatch 累积与完整 batch 损失一致。
- 掩码恢复采用真实覆盖面积，microbatch 同样一致。
- 官方源/权重逐项验签、strict load；6 输出形状与有限值正确。
- 实际反传和一次 AdamW 后 DINO 无梯度且采样参数逐位不变。
- 完整模型 state dict strict reload 通过。

这只是接口与数值健全性验收，不是任务效果结论。长期 GPU 实验应等待独立协议与实现审查通过。
