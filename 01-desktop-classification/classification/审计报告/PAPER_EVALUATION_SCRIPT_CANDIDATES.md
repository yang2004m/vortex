# 论文评价脚本候选审计

## 结论

项目中未找到能够完整实现论文协议的 Aurora 评价脚本。这里“完整协议”是指：

- attention map 逐图 min-max；
- 固定绝对阈值 t=0.2；
- 保留全部有效 connected components，并为每个组件生成 tight enclosing rectangle；
- 读取每张图的全部 GT；
- 多预测框与多 GT 一对一匹配；
- IoU>0.5 才算匹配；
- unmatched prediction=FP，unmatched GT=FN；
- 输出框级 Precision、Recall 和 F1。

检索到的 t=0.2 与 IoU=0.5 只同时存在于未接通的通用 WSOL 辅助代码中。该代码仍只选择最大连通域、每类只产生一个预测框，并计算定位准确率而不是框级 P/R/F1，因此不能认定为论文 Table I 原始脚本。

## 搜索范围

- 全项目 Python、TXT、CSV、XML、日志和被忽略结果目录。
- 搜索 CAM_THR、threshold=0.2、IoU=0.5、findContours、connectedComponents、全部 4k GT、TP/FP/FN、Precision、Recall、F1、一对一匹配和 150 张路径。
- 项目 Python 中没有 F1 计算实现；没有 Hungarian、matched_gt、unmatched_gt 或等价的一对一匹配实现。
- .idea/workspace.xml 只记录运行过或打开过 TS-CAM/eval_loc.py、BackgroundCAM/eval_loc.py 及旧定性可视化脚本，参数为空，不能恢复论文命令。

## 候选 1：遗留 ResNet 定位脚本

- 完整路径：D:\Study\classification\eval_loc_resnet.py
- 模型 import：torchvision.models，构造 ResNet18（第 15 行及模型构造段）。
- checkpoint：D:\Study\classification\result\aurora_resnet_cam\resnet_cam_resnet18_aurora_20251212_180713_best.pth（第 21 行）。
- 数据路径：data\Aurora\loc_test；标注 data\Aurora\box.txt（第 24、27 行）。
- threshold：逐图 min-max 后 top_ratio=0.03，不是绝对 t=0.2（第 37、291–297 行）。
- IoU：大于等于 0.1（第 40、307 行）。
- connected components：findContours 后只取最大 contour，每图最多一个框（第 89–96 行）。
- 全部 GT：否；只读取 parts[1:5]（第 151–175 行）。
- 一对一匹配：否。
- FN/F1：无预测时会计一个 FN；IoU 失败只计 FP、不计该 GT 的 FN；只输出 P/R/mean IoU，不计算 F1（第 304–340 行）。
- Table I 可能性：否。协议、数据规模和指标定义均不匹配。

## 候选 2：遗留 TS-CAM/P2 定位脚本

- 完整路径：D:\Study\classification\TS-CAM\eval_loc.py
- 模型 import：models_vit_tscam_和vis相关.TSCAM（第 11 行）。
- checkpoint：当前常量指向 TS-CAM model_best（第 14 行）；旧 P2 日志未记录真实 checkpoint 路径或哈希。
- 数据路径：data\Aurora\loc_test；标注 data\Aurora\box.txt（第 15、19 行）。
- threshold：逐图 min-max 后 top_ratio=0.03（第 25、219–226 行）。
- IoU：大于等于 0.1（第 28、235 行）。
- connected components：只取最大 contour，每图最多一个框（第 98–114 行）。
- 全部 GT：否；函数名虽为 load_all_gt_boxes，实际只读取 parts[1:5]（第 118–140 行）。
- 一对一匹配：否。
- FN/F1：IoU 失败只计 FP；只输出 P/R，不计算 F1（第 232–256 行）。
- 其他阻塞：加载前过滤 head，随后 strict=False；旧日志出现 72 个 unexpected 和 2 个 missing head 参数。
- Table I 可能性：否。三份可验证旧日志均为 39 图、top_ratio=0.03、IoU=0.1。

## 候选 3：当前 VIT/eval_loc.py

- 完整路径：D:\Study\classification\VIT\eval_loc.py
- 模型 import：VIT.models.CATR.aurora_catr_440_p22，不是 PPCAM（第 15 行）。
- checkpoint：D:\Study\classification\CATR\result\model_best.pth（第 19 行）。
- 数据路径：data\Aurora\loc_test；标注 data\Aurora\box.txt（第 20、23 行）。
- threshold：逐图 min-max 后 top_ratio=0.03（第 28、220–226 行）。
- IoU：大于等于 0.1（第 29、233 行）。
- connected components：只取最大 contour，每图最多一个框（第 82–103 行）。
- 全部 GT：否；只读取 parts[1:5]（第 107–124 行）。
- 一对一匹配：否。
- FN/F1：IoU 失败只计 FP；只输出 P/R，不计算 F1（第 231–252 行）。
- Table I 可能性：否。既不是 PPCAM 入口，也不是论文协议。

## 候选 4：BackgroundCAM/eval_loc.py

- 完整路径：D:\Study\classification\BackgroundCAM\eval_loc.py
- 模型 import：network.WSOLSystem（第 233 行）。
- checkpoint：BackgroundCAM 的 model_best.pth（第 237 行）。
- 数据路径：data\Aurora\loc_test（第 238 行）；有效代码不读取 box.txt。
- threshold：背景图固定阈值 0.75，或可选 quantile；不是 t=0.2（第 248–249、371–376 行）。
- IoU：无。
- connected components：connectedComponentsWithStats 会枚举组件，但 MAX_BOXES=1，随后截断为一个框（第 256、386–401 行）。
- 全部 GT / 一对一匹配 / FN / F1：均无。
- Table I 可能性：否。它只生成可视化和框，不计算指标。

## 候选 5：TS-CAM 通用 WSOL 辅助代码

- 完整路径：D:\Study\classification\TS-CAM\lib\cams_deit.py
- 模型 import / checkpoint / 数据路径：该文件只是辅助库，不自行构造模型、加载 checkpoint 或选择数据。
- threshold：resize_cam 做 min-max；get_bboxes 默认 cam_thr=0.2（第 9–15、31–42 行）。TS-CAM\lib\config\default.py 第 42 行也固定 CAM_THR=0.2。
- IoU：gt-known 分支使用大于等于 0.5；cls_loc_err 使用严格大于 0.5，边界口径不统一（第 221、264–287 行）。
- connected components：findContours 后只取最大 contour，每个类别最多一个框（第 45–55 行）。
- 全部 GT：内层函数能把 bbox 字符串解析为全部 4k 坐标，并对所有 GT 取最大 IoU（第 173–214、264–291 行）。
- 一对一匹配：否；单预测框只需命中任一 GT，其他 GT 不会成为 FN。
- FN/F1：不计算；输出 WSOL top-1/top-5/gt-known 定位准确率。
- 调用链状态：全项目仅定义 evaluate_cls_loc，未发现有效 import 或调用。Aurora loader 还只读取首 4 坐标并按 xywh 处理。
- Table I 可能性：不能确认，当前证据判定为否。它只证明仓库曾保留通用 t=0.2/IoU=0.5 代码习惯，不证明执行过论文评价。

## 候选 6：BackgroundCAM 的同源辅助代码

- 完整路径：D:\Study\classification\BackgroundCAM\lib\cams_deit.py
- 代码关系：与 TS-CAM\lib\cams_deit.py 的文件内容哈希相同。
- 模型 / checkpoint / 数据：无独立入口。
- threshold、IoU、连通域、GT 和指标：与候选 5 相同。
- Table I 可能性：否；没有 Aurora 原始运行命令、逐图框或汇总结果链。

## 候选 7：CATR 通用评价链

- 完整路径：
  - D:\Study\classification\CATR\main.py
  - D:\Study\classification\CATR\engine.py
  - D:\Study\classification\CATR\utils.py
- 模型 import：CATR main 中的 models/engine 通用入口；当前 datasets.py 只支持 CUB 和 IMNET，不支持 Aurora。
- checkpoint：由 main.py 的 args.resume 运行时传入，没有冻结的 Aurora Table I checkpoint。
- 数据路径：CUB test 或 ImageNet val；不是当前 Aurora 150 集。
- threshold：utils.py 有 min-max 和 get_bboxes 默认 0.2，但 main.py eval 实际选择 ImageNet 0.15、其他 0.1；训练后还会扫描 0.02–0.20 或 0.09–0.11（main.py 第 596–605、697–706 行）。
- IoU：engine.py 用大于等于 0.5 计算定位准确率（第 151–184 行）。
- connected components：utils.py 只取最大 contour，一个框（第 288–298 行）。
- 全部 GT / 一对一匹配：当前 loader 返回单 GT；无多框匹配。
- FN/F1：不计算，输出 Loc Acc@1/5/GT。
- Table I 可能性：否。协议、数据入口和指标类型均不匹配。

## 候选 8–10：论文定性图片脚本

| 完整路径 | 模型与 checkpoint | 输入 | threshold | 连通域/GT/指标 | Table I |
|---|---|---|---|---|---|
| D:\Study\classification\可以使用到论文里的结果\loc_cam.py | ResNet18；历史 best.pth | data\实验需要的照片（5张） | top_ratio=0.12 | 最大域；不读GT；无指标 | 否 |
| D:\Study\classification\可以使用到论文里的结果\loc_tscam.py | TSCAM；P2 model_best | data\实验需要的照片（5张） | top_ratio=0.05 | 最大域；不读GT；无指标 | 否 |
| D:\Study\classification\可以使用到论文里的结果\loc_CATR.py | aurora_catr_440_p22；CATR model_best | data\Aurora\loc_test（39张） | top_ratio=0.06 | 最大域；不读GT；无指标 | 否 |

这些脚本及对应少量 PNG 只能作为定性可视化候选，不能作为 Table I 原始结果链。

## 原始结果链检查

- Table I/II 每一行的完整 Acc/P/R/F1 四元组，在排除 Markdown 后的日志、TXT、CSV 和 Python 输出中均为 0 个文件命中。
- 个别小数会在训练 batch loss 或分类 accuracy 中偶然出现，例如当前 P2 日志的 val 78.26、70.23，或 TS-CAM 日志中的 59.13、63.97；它们没有与对应 Table 行的其他指标共同出现，方法和上下文也不一致，属于数字碰撞。
- a_correct_result 下可追溯的三份定位日志只包含 39 张图：
  - P2：TP=29、FP=10、FN=0、P=74.36%、R=100%；
  - TS-CAM：TP=26、FP=13、FN=0、P=66.67%、R=100%；
  - ResNet CAM：TP=8、FP=31、FN=0、P=20.51%、R=100%。
- 上述旧结果没有 F1，且使用首 GT、top_ratio=0.03、IoU=0.1；不能生成论文 Table I。
- a_correct_result/bcam 和 a_correct_result/catr 只有派生 PNG，没有日志、CSV、JSON、逐图预测框或匹配记录。

最终判定：可靠的论文原始评价脚本未找到；论文 Table I/II 原始结果链未找到。

