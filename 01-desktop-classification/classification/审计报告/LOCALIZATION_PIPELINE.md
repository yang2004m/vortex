# PPCAM 定位与论文评价协议恢复审计

## 1. 当前模型内部定位调用链

当前 VIT/models/Deit.py 的推理分支：

1. p2.forward_features；
2. 8 个 Block2 的 eval 分支生成 new_weight（PSAM）；
3. 收集并跨层组合得到 PSA，形状约为 B×1×20×20；
4. Conv2d 分类头生成 SAF，形状约为 B×2×20×20；
5. 当前有效代码使用 cams=feature_map；
6. 返回 ReLU(SAF)。

因此当前真实定位图是 SAF only。论文公式写为 PSA×SAF，二者不一致。PSAM 只在推理分支执行，不参与分类反向传播。

## 2. 当前不存在可靠的 PPCAM 论文评价入口

- VIT/eval_loc.py 导入 aurora_catr_440_p22 并加载 CATR checkpoint，不是 PPCAM。
- TS-CAM/eval_loc.py 导入独立模型副本，过滤 head 后 strict=False，且不对应当前 Deit.py。
- eval_loc_resnet.py 是 ResNet CAM/Grad-CAM 遗留入口。
- BackgroundCAM/eval_loc.py 只生成可视化和背景连通域框，不读 GT、不算指标。
- 可以使用到论文里的结果目录下的脚本只处理 5 张或 39 张定性图，不计算统一指标。

项目中没有一份入口同时满足当前 PPCAM、候选 checkpoint、论文 150 张定位集、冻结评价协议和完整逐图输出链。

## 3. 论文明确协议与 legacy 脚本对照

论文协议来自用户对正文的复核。

| 评价步骤 | 论文协议 | 39 张 legacy 脚本 | 判断 |
|---|---|---|---|
| 数据量 | 150 张 | 39 张 | 不一致 |
| GT | 每图可有多个涡旋 | box.txt 有多框，但只读首框 | 不一致 |
| map 归一化 | min-max | min-max | 一致 |
| threshold | 固定绝对 t=0.2 | top_ratio=0.03 分位数 | 不一致 |
| 连通域 | 全部有效 connected components | 只取最大 contour | 不一致 |
| 预测框 | 每组件 tight rectangle，可多框 | 每图最多一个框 | 不一致 |
| IoU | 严格大于 0.5 | 大于等于 0.1 | 不一致 |
| 匹配 | 多预测框与多 GT 一对一 | 单框与首 GT | 不一致 |
| FP | unmatched prediction | IoU 失败计 FP | 仅部分相似 |
| FN | unmatched GT | IoU 失败不计 FN；仅无预测时加一个 FN | 不一致 |
| 指标 | P/R/F1 | P/R；无 F1 | 不一致 |

这些差异会改变框数量、TP/FP/FN 和最终 P/R/F1，不是可忽略的实现细节。

## 4. 现存 39 张定位集

- 图片目录：data/Aurora/loc_test；
- 图片数：39；
- 标注：data/Aurora/box.txt；
- 标注行数：39；
- GT 总数：45；
- 多 GT 图片：5；
- 图片名与标注名完全覆盖。

多框图片：

- N20060303G040750.jpg：3 框；
- N20080111G052920.jpg：2 框；
- N20080128G164750.jpg：2 框；
- N20080304G034400.jpg：2 框；
- N20091125G050710.jpg：2 框。

现有 TS-CAM/eval_loc.py、VIT/eval_loc.py 和 eval_loc_resnet.py 都只取 parts[1:5]，共忽略后续 6 个 GT。

### 多 GT 被忽略的指标影响

- 若预测命中第二或第三个 GT，但不命中首 GT，现有脚本会把有效预测误计为 FP；TP 可能少计，Precision 可能下降。
- 后续 GT 从不进入评价，因此不会成为 FN；Recall 分母被缩小，Recall 会系统性偏高。
- IoU 未达阈值时，旧脚本只增加 FP，不同时把未匹配 GT 计为 FN，Recall 可继续保持 1.0。
- F1 依赖失真的 Precision/Recall，无法从旧日志可靠恢复。
- 旧 P2 日志的 TP=29、FP=10、FN=0、Recall=1.0 不是标准多框检测 Recall。

## 5. 150 张论文定位集恢复结果

全项目只读扫描：

- 图像文件：38303；
- 直接含图目录：47；
- 递归含图目录：71；
- 恰好 150 张的目录：0；
- 140–160 张范围目录：0；
- 唯一 box.txt：data/Aurora/box.txt；
- 150 行框标注：0；
- loc_images 目录：0；
- JSON/MAT/NPY/NPZ 定位标注：0；
- RAR/7Z/TAR/GZ 备份：0。

两个 ZIP：

- data/Aurora-Vortex-Classification-Dataset.zip：5475 张分类图，没有定位标注，与 loc_test 的39个文件名交集为0；
- PPCAM_docs_v2_20260716.zip：只有4个 Markdown 文档，没有图像。

旧 TS-CAM/BackgroundCAM 的 AURORADataset 明确期待 dataset-root/loc_images 和同根 box.txt，但该目录已缺失。其 parser 仍只读首4坐标，并把坐标按 xywh 处理，与当前多 GT xyxy 文本也不兼容。

结论：未找到论文 150 张定位集或对应多框标注。

## 6. Fig.4/Fig.5 与定性图候选

项目中没有论文 PDF、DOCX、TeX，也没有 Fig.4、Fig.5、Figure 4 或 Figure 5 的显式文本映射，不能严格确认论文图号。

最强定性候选：

- data/实验需要的照片：5 张；同一 5 个 ID 在论文结果候选目录的 CAM、CATR、P2、TSCAM 输出中反复出现。仅 N20060303G040750 在当前 box.txt 中，且有 3 个框；其余 4 张来自分类 train 正类且无框。5 张均疑似经过重编码或处理。
- 不同情景下实验(大论文的消融实验)/不同情景实验：8 张；其中 3 张是 loc_test 精确副本并对应 7 个框，另外 5 张来自分类 train/val 且无框。

二者都只能称为定性混合集，不能恢复论文 150 张定位集。

## 7. t=0.2 / IoU=0.5 代码候选

TS-CAM/lib/cams_deit.py 及 BackgroundCAM 的同源副本包含：

- resize_cam min-max；
- get_bboxes 默认 cam_thr=0.2；
- CAM_THR 默认值 0.2；
- bbox 字符串全部 4k 解析；
- IoU 0.5 判定。

但该候选不满足论文完整协议：

- findContours 后只选最大 contour；
- 一个类别只生成一个框；
- 多 GT 只取最大 IoU，没有一对一匹配；
- 未匹配 GT 不计 FN；
- 不输出框级 P/R/F1；
- gt-known 分支使用大于等于 0.5，cls_loc_err 使用严格大于 0.5，边界还不统一；
- 当前仓库没有有效调用该函数的 Aurora 入口；
- 四份训练日志虽打印 CAM_THR=0.2，但只有分类训练输出，没有 localization 结果。

它只能证明存在未接通的通用 WSOL 代码候选，不能证明这是论文原始评价脚本。

## 8. Table I 不可复现判断

当前 39 张、top_ratio=0.03、IoU=0.1、单最大域和首 GT 规则不能直接用于复现 Table I。即使把 map 从 SAF only 改为 PSA×SAF，协议差异仍会主导结果，无法判断论文—代码一致性。

P0-1A 必须等待 150 张定位集、全部多框 GT 和完整论文评价规则恢复。P0-1B 即使未来获准，也只能标记为 39 张 legacy subset 探索性诊断，不得与 Table I 直接比较。
