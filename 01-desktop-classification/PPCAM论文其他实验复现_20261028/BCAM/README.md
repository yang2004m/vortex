# B-CAM有界复现

使用作者公开ResNetBCAM源码，双互斥聚合器＋双分类器＋stagger四项损失和detach路径，不使用旧本地lightning替代版。作者原源保持，运行副本仅删除一个作者包中不存在且本方法未用到的mislabel导入，diff保留。

输入224RGB、原生28×28特征、large_feature_map=True，MEA头60；固定源自论文的loss四系数1/.3/.3/.2。作者Train.sh的M100／全1系数与论文不同，这里提前选择并留存，不能看结果切换。

本轮沿用5475训练／603验证原清单和旧PPCAM68400批次身份顺序，不改图与标签。预定seed26新随机初态、无ImageNet预训练；100轮／batch8／AdamW1e-4／WD.05／cosine／类加权主CE与HFlip/ColorJitter，其他三项保持官方soft-margin公式。上述与作者预训练／SGD／原数据设置不同，不能称原论文完整数值重现。与PPCAM的440灰度也存在输入与骨干差异。

保留直接前景／背景逐像素分类得分以及argmax二值mask；这是论文的前向读出与模型return_cam接口，不冒称等同作者inference.py中的CUB梯度生成器。固定class1，不用GT选热图，不计算定位F1或自动正确性。连续得分固定阈值0.2；原生二值mask保持0/1，不把全1mask归一化为全0。

每轮分类CE、正确率、logits和训练stagger目标分别记录；两种量不混称CE。完整初态／last／best／final、原始热图和原图xyxy保留。8小时／4GiB／C剩余20GiB，AMP跳步最多256、不重放，无自动恢复。当前仅CPU准备；CAM尚运行时不能做本组GPU预检或正式训练。
