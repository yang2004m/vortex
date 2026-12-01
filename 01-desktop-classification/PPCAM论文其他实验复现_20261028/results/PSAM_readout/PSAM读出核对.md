# PSAM有／无定位读出核对

本步骤复用已完成的PPCAM最终第100轮与选择第96轮各39张原始前向产物，新增训练0、前向0。两侧分类权重和logits相同。

无PSAM指原始空间注意力SA×SAF；有PSAM指通道调制后PSA×SAF。两侧都保留已经训练的骨干通道注意力，不能把“无PSAM”解释为删除骨干通道分支。

| 权重 | 读出 | 图像数 | 未输出框图像数 | 框总数 |
|---|---|---:|---:|---:|
| final | without_PSAM | 39 | 14 | 96 |
| final | with_PSAM | 39 | 14 | 104 |
| best | without_PSAM | 39 | 14 | 99 |
| best | with_PSAM | 39 | 14 | 108 |

这些数量是输出清单，不是定位正确性结论。不计算F1，不按旧人工框自动打对错。四种原始热图和框仍保留在上一轮完整图册，M1为无PSAM，M3为有PSAM；M0／M2为补充读出。实际技术读图范围沿用上一轮的预选4张20面板，不声称已人工看完全部39张。

本目录coordinates.csv提供两侧完整原图连续xyxy，空输出同样保留。raw_readout_records.json保留来源SHA、权重SHA、共享logits及两侧原始框；reuse_receipt.json将全部NPZ与源记录签名。
