# TS-CAM有界复现

直接使用作者vasgaowei/TS-CAM固定commit的纯空间Transformer源码，不使用本地TS-CAM目录中混入的PPCAM通道版本。DeiT-small：224RGB、patch16、384维、12层6头，3×3类别卷积＋GAP。最终读出为逐层、逐头注意力与类别语义图相乘，保留原始有符号数组，固定class1，不用GT选通道。

相同5475训练／603验证清单、原PPCAM准确68400批次身份顺序；不改图／标签，不重抽。提前固定seed26新随机初态、无ImageNet预训练，100轮／batch8／AdamW1e-4／WD.05／cosine／类加权CE／HFlip与ColorJitter。它与作者原数据和预训练调度不同，与PPCAM440灰度／512维8层8头也不同；不伪称原论文完全同条件或已重现原Table I数值。

8小时／4GiB／剩余20GiB／最多256AMP跳步，无自动恢复或隐藏重放。每轮保存分类CE／accuracy与logits、完整初态及last／best／final，两状态各39图原始热图／框／原坐标；无定位F1、无自动框正确性。BCAM交付且持久退出全部为0后才允许本组GPU预检与正式训练；当前阶段仅CPU检查。
