# 独立科研图报告视觉 P2

结论：**PASS，可接受，保留两项非阻断排版备注**。10 逻辑报告图（raw3 / process3 / result3 / flow1）最新彩色与灰度共20视图已全部实际打开。初版20视图中8图必要问题，经作者v3批次修复后均逐PNG复读关闭；本轮实际复读20次，其中18个变化视图、2个未变化重建视图额外复读，总实际40视图。

最终 manifest SHA256：`0050ef68242e37ae45c334bbcd3ce2a1eaab710a2fd3ebacd01f64e1446de070`。

审读独立于作者；工具为 **functions.view_image(detail=original)**。每PNG实读前现场计算SHA256并记UTC；结束后再次逐文件比对，latest20全部与读图时SHA及v3 manifest一致。没有以manifest、程序检查、接触表替代实际读图。源数据/图像未由reviewer改动，只写本JSON/MD，无训练/GPU操作。case6由root单独实际读图回执覆盖。

## 通过的科学范围

四臂各1500更新、单seed2026、DINO冻结。公共63是无标注便利输入，A1实际1252/4380 unique，每辅助流1500 draws。合成test F1约.918–.933与历史39图45框TP全0/F1为0分开表达；40负图为非专家筛选、recall/F1未定义null。未画伪误差棒、未称稳定改善或真实事件验证；val增益1.733pp未达3pp扩展门槛。

## 首轮问题与复读闭环

| 图 | 首轮问题 | v3实际彩灰复读 |
|---|---|---|
| raw_q1_synthetic_morphology | b右上图例覆盖test约500–525°、25–31 instances峰值及相邻线段；必须移至空白区或轴外。 | 首轮legend遮峰问题已实际彩灰复读关闭。 |
| raw_q2_input_appearance | b右下图例覆盖typhoon约luma .37–.39、CDF .03–.23起始阶梯。 | 首轮legend遮段和灰度缺marker映射均已实际复读关闭。 |
| process_q1_detection_losses | c右上图例压住约step1000–1450、loss .08–.10的淡原始spike；需移出并扩y范围。 | 首轮c范围裁切与legend遮raw峰均实际复读关闭。 |
| process_q1_geometry_losses | c右下图例遮挡curve约loss .326–.340、CDF0–.25。 | 首轮c图例遮挡与灰度arm key不足已实际复读关闭。 |
| result_q1_synthetic_localization | b右上图例覆盖test F1整组四点，必要修复移至轴外/空白区。 | 首轮test F1 legend遮挡已实际彩灰复读关闭。 |
| result_q2_historical_diagnostics | b“Filled:39 positive images”文字压住G1A0约.0256方形观测点，需移到空白区域；a/c未见实质遮挡。 | 首轮注释压点问题已实际复读关闭；b零点贴轴作为轻微note保留。 |
| result_q1_factorial_contrasts | a底部“G x A interaction”左段G x被裁；b -.28数字与零线相穿，建议负差值文字向左放或加白底。 | 首轮长标签裁切与零线压字均实际复读关闭。 |
| flow_overall_model | 三处节点轮廓被axes裁切：左上/左下左边界缺失、底部final下边框缺失，需扩大axes范围或缩内节点。 | 首轮三处节点边界裁切均实际彩灰复读关闭。 |

必要问题全部关闭。保留两项非阻断排版备注：composition的b标号仍轻触表顶框线，表头/数值可读；historical的b零点marker贴y=0边界呈半形，零值位置与统计含义明确。几何两臂尾分布极接近，标记重合是实际数值关系，增加方/菱键后可辨，没有人为错开曲线。

## 最新20条实际读图记录

### raw_q1_data_composition / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\raw_q1_data_composition.png`
- 实读UTC：2026-10-18T13:00:15.9131856Z；SHA256：`748ca0d1e77483aa878bba5b133d4fd4fe41c8e043328b863be711413d1fad91`；与最终manifest及结束复核一致。
- 实际观察：a为六组对数计数点图（32、31、4380、1095、39、40）；b为四臂输入Unique/Draws表，A1 aurora=1252/1500，syn det=6000/6000。
- 可读性：标题、长类别名、表内数和两行图注清楚，无乱码。
- 轴/单位：横轴Eligible / diagnostic images (log scale)，计数单位为图；表明确Unique与Draws。
- 样本n：公开32+31=63；eligible4380、原val1095；历史39/40；每臂1500更新、每辅助流1500draws。
- 误差/重复：描述性计数，无误差棒/显著性；没有把draws称独立样本。
- 彩/灰辨识：全黑计数点和表，语义不依赖颜色。
- 范围：所有六计数点及16行表均完整；同源数值不变。
- 结论边界：图注明确public63是无标注便利输入，pool不同于sampled unique/draws。
- 裁切/重叠：b已右移但仍与表上横框线轻触；不遮表头或数值，保留非阻断轻微排版项。其余无文字裁切或遮数据。
- 复读闭环：轻微项仅改善水平位置，仍轻触顶框线，接受并明确保留note。
- 状态：**PASS**；备注：b标号仍轻触表顶框线，不影响表头/数据辨认。。

### raw_q1_data_composition / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\raw_q1_data_composition_grayscale.png`
- 实读UTC：2026-10-18T13:00:16.8105447Z；SHA256：`fc3f6a046f6b1e06d092f973b587ea20e19f1d2baa05b7b04d89de5975e31ab8`；与最终manifest及结束复核一致。
- 实际观察：a为六组对数计数点图（32、31、4380、1095、39、40）；b为四臂输入Unique/Draws表，A1 aurora=1252/1500，syn det=6000/6000。
- 可读性：标题、长类别名、表内数和两行图注清楚，无乱码。
- 轴/单位：横轴Eligible / diagnostic images (log scale)，计数单位为图；表明确Unique与Draws。
- 样本n：公开32+31=63；eligible4380、原val1095；历史39/40；每臂1500更新、每辅助流1500draws。
- 误差/重复：描述性计数，无误差棒/显著性；没有把draws称独立样本。
- 彩/灰辨识：灰度与彩色等价，数值/分组完整可辨。
- 范围：所有六计数点及16行表均完整；同源数值不变。
- 结论边界：图注明确public63是无标注便利输入，pool不同于sampled unique/draws。
- 裁切/重叠：b已右移但仍与表上横框线轻触；不遮表头或数值，保留非阻断轻微排版项。其余无文字裁切或遮数据。
- 复读闭环：轻微项仅改善水平位置，仍轻触顶框线，接受并明确保留note。
- 状态：**PASS**；备注：b标号仍轻触表顶框线，不影响表头/数据辨认。。

### raw_q1_synthetic_morphology / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\raw_q1_synthetic_morphology.png`
- 实读UTC：2026-10-18T13:00:46.2288221Z；SHA256：`208247ae2d8db114d0cddce5c332c05d6a1f3090673ccfd5fa18787d0b18b728`；与最终manifest及结束复核一致。
- 实际观察：a框面积比ECDF；b可见累计转角目标数直方图。train80框、val182框、test182框；train分布面积比略靠左。
- 可读性：共同图例移至图顶、a/b等高，标题/轴/图注完整清楚，无乱码。
- 轴/单位：a横轴目标可见框面积/图面积，纵轴ECDF0–1；b转角degrees，纵轴Target instances从0。
- 样本n：train为128实际detector draws中的80框；validation/test各256图、各182框。
- 误差/重复：无误差棒；ECDF/直方图为描述性分布，不推断种子差异。
- 彩/灰辨识：蓝圆实、橙方虚、绿三角点划可辨；共用legend清楚。
- 范围：面积比ECDF0–1、转角直方图所有数据均完整；test约500–525°峰31现在全部显露。
- 结论边界：图注明确log训练/arch保留集，生成器不定义真实极光涡旋。
- 裁切/重叠：共同图例已在两panel之外；直方图峰值和全部曲线无遮挡，无裁切/面板相侵。
- 复读闭环：首轮legend遮峰问题已实际彩灰复读关闭。
- 状态：**PASS**。

### raw_q1_synthetic_morphology / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\raw_q1_synthetic_morphology_grayscale.png`
- 实读UTC：2026-10-18T13:00:47.1241374Z；SHA256：`72b9b9be3329cb79e767073ee36e26f9139f4fde017739c0538dacfeb14a1c37`；与最终manifest及结束复核一致。
- 实际观察：a框面积比ECDF；b可见累计转角目标数直方图。train80框、val182框、test182框；train分布面积比略靠左。
- 可读性：共同图例移至图顶、a/b等高，标题/轴/图注完整清楚，无乱码。
- 轴/单位：a横轴目标可见框面积/图面积，纵轴ECDF0–1；b转角degrees，纵轴Target instances从0。
- 样本n：train为128实际detector draws中的80框；validation/test各256图、各182框。
- 误差/重复：无误差棒；ECDF/直方图为描述性分布，不推断种子差异。
- 彩/灰辨识：圆/方/三角和实/虚/点划充分冗余；b的31峰和邻段在灰度完整显示。
- 范围：面积比ECDF0–1、转角直方图所有数据均完整；test约500–525°峰31现在全部显露。
- 结论边界：图注明确log训练/arch保留集，生成器不定义真实极光涡旋。
- 裁切/重叠：共同图例已在两panel之外；直方图峰值和全部曲线无遮挡，无裁切/面板相侵。
- 复读闭环：首轮legend遮峰问题已实际彩灰复读关闭。
- 状态：**PASS**。

### raw_q2_input_appearance / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\raw_q2_input_appearance.png`
- 实读UTC：2026-10-18T13:01:18.5783263Z；SHA256：`81b329aaab0cbdc6030879d45b7c31ee302cb1ed4ac6ec5189c634137c1d7f7c`；与最终manifest及结束复核一致。
- 实际观察：a为Mean luma–RMS contrast散点；b为四域亮度ECDF。synthetic128低亮低对比，galaxy32更暗，typhoon31较亮，aurora128跨度宽。
- 可读性：图顶共同图例带圆/方/三角/菱键，轴/样本n/公式和限制均清楚，无乱码裁切。
- 轴/单位：Mean luma[0,1]与RMS luma contrast[0,1]；b ECDF0–1；RGB224后计算。
- 样本n：synthetic128、galaxy32、typhoon31、aurora128固定结果无关子集；128 aurora是实际unique适配输入中SHA选取。
- 误差/重复：描述性散点/ECDF，无误差棒、显著性或总体推断。
- 彩/灰辨识：四类颜色与marker共同键可直接对应散点；ECDF线型一致可辨。
- 范围：散点和四ECDF完整，typhoon的luma约.37–.39、CDF.03–.23起始阶梯现全部显露。
- 结论边界：Convenience sampling limits population interpretation明确；无声称公共数据有螺旋标签。
- 裁切/重叠：图例移至panel之外；scatter/ECDF/文字互不遮挡，面板间距足。
- 复读闭环：首轮legend遮段和灰度缺marker映射均已实际复读关闭。
- 状态：**PASS**。

### raw_q2_input_appearance / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\raw_q2_input_appearance_grayscale.png`
- 实读UTC：2026-10-18T13:01:19.4718893Z；SHA256：`14b97b431a65290ac7f88d2864cf974fb20409cfe00d3198c8c0f6ffff0ca74a`；与最终manifest及结束复核一致。
- 实际观察：a为Mean luma–RMS contrast散点；b为四域亮度ECDF。synthetic128低亮低对比，galaxy32更暗，typhoon31较亮，aurora128跨度宽。
- 可读性：图顶共同图例带圆/方/三角/菱键，轴/样本n/公式和限制均清楚，无乱码裁切。
- 轴/单位：Mean luma[0,1]与RMS luma contrast[0,1]；b ECDF0–1；RGB224后计算。
- 样本n：synthetic128、galaxy32、typhoon31、aurora128固定结果无关子集；128 aurora是实际unique适配输入中SHA选取。
- 误差/重复：描述性散点/ECDF，无误差棒、显著性或总体推断。
- 彩/灰辨识：共用legend已带圆/方/三角/菱，灰度可直接映射a散点类；b线型可分，无遮挡。
- 范围：散点和四ECDF完整，typhoon的luma约.37–.39、CDF.03–.23起始阶梯现全部显露。
- 结论边界：Convenience sampling limits population interpretation明确；无声称公共数据有螺旋标签。
- 裁切/重叠：图例移至panel之外；scatter/ECDF/文字互不遮挡，面板间距足。
- 复读闭环：首轮legend遮段和灰度缺marker映射均已实际复读关闭。
- 状态：**PASS**。

### process_q1_detection_losses / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\process_q1_detection_losses.png`
- 实读UTC：2026-10-18T13:02:12.2527503Z；SHA256：`c13bd1f846e5f403d73c409419e894f594bf7053695491ef065e2e0a323368da`；与最终manifest及结束复核一致。
- 实际观察：a center focal、b 10×normalized WH L1整体下落；c offset smooth L1中位线约.03–.04，四臂轨迹接近，淡线为逐步原始值。
- 可读性：共同四臂图例位于图顶，a/b/c等高，坐标和两行统计说明完整清楚。
- 轴/单位：x Optimizer step至1500；y为center focal、10×归一WH L1、offset smoothL1，无物理单位。
- 样本n：每臂1500 optimizer steps，seed2026；粗线固定不重叠50步中位数。
- 误差/重复：没有误差带；caption明确不估计between-seed uncertainty，不将step波动当种子重复。
- 彩/灰辨识：固定四臂颜色+圆方三角菱+线型可辨；重合观测保持真实。
- 范围：c扩至约0–.125，全部原始offset峰可见；最大.116187945低于上限并有余量；a/b原始值均完整。
- 结论边界：仅支持训练目标轨迹变化，不证明真实定位改善。
- 裁切/重叠：图例已移出三个panel；原右上raw尖峰显露；无点线/文字遮挡与裁切。
- 复读闭环：首轮c范围裁切与legend遮raw峰均实际复读关闭。
- 状态：**PASS**。

### process_q1_detection_losses / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\process_q1_detection_losses_grayscale.png`
- 实读UTC：2026-10-18T13:02:13.1283707Z；SHA256：`3a0801a55798c0e4dbd8779c23fdb805f2625bc48d7ecedf2f31e19ec8a43970`；与最终manifest及结束复核一致。
- 实际观察：a center focal、b 10×normalized WH L1整体下落；c offset smooth L1中位线约.03–.04，四臂轨迹接近，淡线为逐步原始值。
- 可读性：共同四臂图例位于图顶，a/b/c等高，坐标和两行统计说明完整清楚。
- 轴/单位：x Optimizer step至1500；y为center focal、10×归一WH L1、offset smoothL1，无物理单位。
- 样本n：每臂1500 optimizer steps，seed2026；粗线固定不重叠50步中位数。
- 误差/重复：没有误差带；caption明确不估计between-seed uncertainty，不将step波动当种子重复。
- 彩/灰辨识：灰度下marker/线型冗余仍可辨；淡原始轨迹拥密是数据本身，中位线明确，最大峰完整。
- 范围：c扩至约0–.125，全部原始offset峰可见；最大.116187945低于上限并有余量；a/b原始值均完整。
- 结论边界：仅支持训练目标轨迹变化，不证明真实定位改善。
- 裁切/重叠：图例已移出三个panel；原右上raw尖峰显露；无点线/文字遮挡与裁切。
- 复读闭环：首轮c范围裁切与legend遮raw峰均实际复读关闭。
- 状态：**PASS**。

### process_q1_geometry_losses / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\process_q1_geometry_losses.png`
- 实读UTC：2026-10-18T13:03:18.3430274Z；SHA256：`acff1530613756614232b60debce8cb0fe6192353362c2d7fb456ef3fed6fc72`；与最终manifest及结束复核一致。
- 实际观察：仅G1A0/G1A1：a balanced curve BCE约.7降.34；b axial direction约.84降.01；c尾250step curve约.34与tangent约.01两组ECDF。
- 可读性：共同四项图例移至顶部、每项含arm marker，三panel及图注清楚；无乱码。
- 轴/单位：a/b x为optimizer step，y为平衡BCE/轴向方向loss；c横轴logged geometric loss、纵轴tail-step ECDF0–1。
- 样本n：仅两个G1臂；尾窗steps1251–1500=250step/臂；不是独立实验重复。
- 误差/重复：无误差棒，图注明确尾step非replicates；无保存几何预测张量。
- 彩/灰辨识：a/b保留橙方/紫菱；c curve实线/tangent虚线且各arm加方/菱marker。
- 范围：a/b1500step全程与c两簇尾ECDF均完整；旧legend下的curve低CDF段现在显露。
- 结论边界：G0零是开关关闭不是误差为零；几何loss下降不等同机制因果证明。
- 裁切/重叠：c数据区图例已移除，无数据/文字遮挡；极接近的两臂曲线如实重合。
- 复读闭环：首轮c图例遮挡与灰度arm key不足已实际复读关闭。
- 状态：**PASS**；备注：a/b线型按arm、c线型按curve/tangent；颜色与arm marker跨面板保持一致。。

### process_q1_geometry_losses / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\process_q1_geometry_losses_grayscale.png`
- 实读UTC：2026-10-18T13:03:19.2087095Z；SHA256：`c6cad56348eab511c3d3db4f6dfe9d6509168b12d497e4945fb4769b5a0213b8`；与最终manifest及结束复核一致。
- 实际观察：仅G1A0/G1A1：a balanced curve BCE约.7降.34；b axial direction约.84降.01；c尾250step curve约.34与tangent约.01两组ECDF。
- 可读性：共同四项图例移至顶部、每项含arm marker，三panel及图注清楚；无乱码。
- 轴/单位：a/b x为optimizer step，y为平衡BCE/轴向方向loss；c横轴logged geometric loss、纵轴tail-step ECDF0–1。
- 样本n：仅两个G1臂；尾窗steps1251–1500=250step/臂；不是独立实验重复。
- 误差/重复：无误差棒，图注明确尾step非replicates；无保存几何预测张量。
- 彩/灰辨识：c新增方/菱marker及顶部键，arm可辨；相近ECDF标记重合可看成叠加形，未人为拆开真实数据。
- 范围：a/b1500step全程与c两簇尾ECDF均完整；旧legend下的curve低CDF段现在显露。
- 结论边界：G0零是开关关闭不是误差为零；几何loss下降不等同机制因果证明。
- 裁切/重叠：c数据区图例已移除，无数据/文字遮挡；极接近的两臂曲线如实重合。
- 复读闭环：首轮c图例遮挡与灰度arm key不足已实际复读关闭。
- 状态：**PASS**；备注：a/b线型按arm、c线型按curve/tangent；颜色与arm marker跨面板保持一致。。

### process_q2_reconstruction_losses / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\process_q2_reconstruction_losses.png`
- 实读UTC：2026-10-18T12:59:34.0622650Z；SHA256：`e02ab630505314be30dc57d4b6687959e67b156e40983f196d704e0ab0eb2514`；与最终manifest及结束复核一致。
- 实际观察：a公共恢复目标整体下降；b A0合成尾值约.045、A1极光约.07–.08；c各臂尾250step有效偶步点，A1分布较高且更宽。
- 可读性：三面板、四臂key、坐标及两行图注均清楚，标题/文字无乱码裁切。
- 轴/单位：a/b Optimizer step至1500、masked L1；c纵轴tail domain masked L1、横轴Arm(single seed)。
- 样本n：仅偶步实际辅助更新；尾窗1251–1500中125个有效偶步/臂；四臂单seed。
- 误差/重复：尾点是实际step更新、不当seed uncertainty；无误差棒和显著性。
- 彩/灰辨识：四臂颜色+圆方三角菱/线型一致；c离散臂同时有标签。
- 范围：三面板均留有足够范围，最高尾点约.185完整；x按类别、不连虚假连续。
- 结论边界：只说明观察到恢复目标变化，A0 synthetic/A1 unlabeled aurora与输入前mask说明正确。
- 裁切/重叠：a图例位于高右空区，无数据遮挡；面板间距足，点与刻度完整。
- 复读闭环：v3 manifest把此未变图排在第一项，额外实际重读彩灰2次；SHA与v2完全相同，观察和PASS结论不变。
- 状态：**PASS**。

### process_q2_reconstruction_losses / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\process_q2_reconstruction_losses_grayscale.png`
- 实读UTC：2026-10-18T12:59:34.9305177Z；SHA256：`33b06a26c79783f04ac4a363e55b599ef6e08cfbd20cc67d764a088e3946f6bc`；与最终manifest及结束复核一致。
- 实际观察：a公共恢复目标整体下降；b A0合成尾值约.045、A1极光约.07–.08；c各臂尾250step有效偶步点，A1分布较高且更宽。
- 可读性：三面板、四臂key、坐标及两行图注均清楚，标题/文字无乱码裁切。
- 轴/单位：a/b Optimizer step至1500、masked L1；c纵轴tail domain masked L1、横轴Arm(single seed)。
- 样本n：仅偶步实际辅助更新；尾窗1251–1500中125个有效偶步/臂；四臂单seed。
- 误差/重复：尾点是实际step更新、不当seed uncertainty；无误差棒和显著性。
- 彩/灰辨识：灰度可据线型/marker与横轴臂名识别，同步原始轨迹密集但不遮中位线。
- 范围：三面板均留有足够范围，最高尾点约.185完整；x按类别、不连虚假连续。
- 结论边界：只说明观察到恢复目标变化，A0 synthetic/A1 unlabeled aurora与输入前mask说明正确。
- 裁切/重叠：a图例位于高右空区，无数据遮挡；面板间距足，点与刻度完整。
- 复读闭环：v3 manifest把此未变图排在第一项，额外实际重读彩灰2次；SHA与v2完全相同，观察和PASS结论不变。
- 状态：**PASS**。

### result_q1_synthetic_localization / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\result_q1_synthetic_localization.png`
- 实读UTC：2026-10-18T13:04:03.7347311Z；SHA256：`e5a6c6a8bd31aa027fd42bbc435ca8d0c08ac3d1f41764437c983f3c4de4549f`；与最终manifest及结束复核一致。
- 实际观察：val/test两panel各precision/recall/F1的四臂观测点，下附TP/FP/FN；val169/22/13、172/20/10、170/23/12、169/15/13；test174/23/8、175/18/7、175/22/7、174/22/8。
- 可读性：图顶共同四臂marker图例、下方计数表与两行图注清楚；a/b标题稍重复不影响读取。
- 轴/单位：纵轴Pooled box metric0–1，共用量纲范围；横轴三种指标为分类，未用连线制造趋势。
- 样本n：每split256图、182GT框；final1500、seed2026，score≥.3/NMS.3/strictIoU>.5。
- 误差/重复：每臂一个观测值；无误差棒/显著性声明。
- 彩/灰辨识：四臂圆方三角菱/固定颜色可辨，两个split三指标均完整。
- 范围：两split统一比例轴0–1；所有precision/recall/F1点在内，test F1四点现完整可见。
- 结论边界：图题明确synthetic，无把高合成F1当真实空间能力。
- 裁切/重叠：图例已移至panel之外，test F1不再被遮盖；表/轴标签/图注均完整。
- 复读闭环：首轮test F1 legend遮挡已实际彩灰复读关闭。
- 状态：**PASS**。

### result_q1_synthetic_localization / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\result_q1_synthetic_localization_grayscale.png`
- 实读UTC：2026-10-18T13:04:04.6016551Z；SHA256：`e41128c64c9db426c1851f1b4b455e69e1ece2be103d1b139ecbc2b0aa346cf7`；与最终manifest及结束复核一致。
- 实际观察：val/test两panel各precision/recall/F1的四臂观测点，下附TP/FP/FN；val169/22/13、172/20/10、170/23/12、169/15/13；test174/23/8、175/18/7、175/22/7、174/22/8。
- 可读性：图顶共同四臂marker图例、下方计数表与两行图注清楚；a/b标题稍重复不影响读取。
- 轴/单位：纵轴Pooled box metric0–1，共用量纲范围；横轴三种指标为分类，未用连线制造趋势。
- 样本n：每split256图、182GT框；final1500、seed2026，score≥.3/NMS.3/strictIoU>.5。
- 误差/重复：每臂一个观测值；无误差棒/显著性声明。
- 彩/灰辨识：marker充分区分类别，test F1四点无遮挡；两panel同量纲范围。
- 范围：两split统一比例轴0–1；所有precision/recall/F1点在内，test F1四点现完整可见。
- 结论边界：图题明确synthetic，无把高合成F1当真实空间能力。
- 裁切/重叠：图例已移至panel之外，test F1不再被遮盖；表/轴标签/图注均完整。
- 复读闭环：首轮test F1 legend遮挡已实际彩灰复读关闭。
- 状态：**PASS**。

### result_q2_historical_diagnostics / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\result_q2_historical_diagnostics.png`
- 实读UTC：2026-10-18T13:04:42.5072178Z；SHA256：`a3a9512cce48f8b092d9fb4b1859b432b92e06f7a8fcb60ccb79e40d84521d1a`；与最终manifest及结束复核一致。
- 实际观察：a四臂TP/FN均0/45且整条为FN；b正组/负组每图未匹配预测约0或.025；c G0A0负组40图均0，其他臂39图0及1图1框。
- 可读性：Filled/Open说明已移至图标题下，未压任何观测点；三个panel、图注清楚。
- 轴/单位：a为45历史GT框计数、b predicted unmatched boxes/image从0、c predictions per negative image为计数；非比例轴。
- 样本n：历史正39图/45框；非专家负40图；c标签/点大小为图像数。
- 误差/重复：无误差棒或统计检验；未定义的负recall/F1明确null。
- 彩/灰辨识：颜色+点形、空心/实心区分正负组；a hatchFN和0/45清晰。
- 范围：b上方0.025附近点完整；零点marker仍在下轴0边界而下半被切，数值含义与0位置清楚；a/c完整。
- 结论边界：历史zero-shot诊断并非new-event验证；不能从此图确认真实空间有效性。
- 裁切/重叠：原顶部说明与G1A0方点遮挡已清除；a/c无实质遮挡。b零marker半形为非阻断边界项。
- 复读闭环：首轮注释压点问题已实际复读关闭；b零点贴轴作为轻微note保留。
- 状态：**PASS**；备注：b零点marker在y=0边界呈半形；零值可定位、不损失计数，非阻断。。

### result_q2_historical_diagnostics / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\result_q2_historical_diagnostics_grayscale.png`
- 实读UTC：2026-10-18T13:04:43.4053245Z；SHA256：`39e4c45edb56a706362b120ba212bbe72f5e7246fc70c2179a0c9ca18bd36cde`；与最终manifest及结束复核一致。
- 实际观察：a四臂TP/FN均0/45且整条为FN；b正组/负组每图未匹配预测约0或.025；c G0A0负组40图均0，其他臂39图0及1图1框。
- 可读性：Filled/Open说明已移至图标题下，未压任何观测点；三个panel、图注清楚。
- 轴/单位：a为45历史GT框计数、b predicted unmatched boxes/image从0、c predictions per negative image为计数；非比例轴。
- 样本n：历史正39图/45框；非专家负40图；c标签/点大小为图像数。
- 误差/重复：无误差棒或统计检验；未定义的负recall/F1明确null。
- 彩/灰辨识：点形/空心实心/hatch仍充分；移出说明后上方全部观测可直接读取。
- 范围：b上方0.025附近点完整；零点marker仍在下轴0边界而下半被切，数值含义与0位置清楚；a/c完整。
- 结论边界：历史zero-shot诊断并非new-event验证；不能从此图确认真实空间有效性。
- 裁切/重叠：原顶部说明与G1A0方点遮挡已清除；a/c无实质遮挡。b零marker半形为非阻断边界项。
- 复读闭环：首轮注释压点问题已实际复读关闭；b零点贴轴作为轻微note保留。
- 状态：**PASS**；备注：b零点marker在y=0边界呈半形；零值可定位、不损失计数，非阻断。。

### result_q1_factorial_contrasts / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\result_q1_factorial_contrasts.png`
- 实读UTC：2026-10-18T13:05:23.1308276Z；SHA256：`60b2a391e4feb82f9d618922c36b969914848c0345ca9e3857dc96998a5dff5b`；与最终manifest及结束复核一致。
- 实际观察：val五差值+1.36、+1.68、+.05、+.37、interaction+.32；test+1.51、-.28、+.53、-1.27、interaction-1.80pp。
- 可读性：两panel长interaction标签已换两行且完整可见，数字标注清楚；无乱码或文字裁切。
- 轴/单位：横轴Observed F1 change(pp，即F1百分点)，两panel同约-3.1至2.8并有0线；纵轴五预定义差值。
- 样本n：四臂单seed；val/test各256图，差值从该split pooled F1而来，非重复实验。
- 误差/重复：无区间/误差棒；图注明确single seed、no stability/statistical superiority。
- 彩/灰辨识：普通差值蓝圆、交互黑菱，行名和数值一一对应。
- 范围：全部正负差值点与标注在显示范围内；interaction标签左右边距足。
- 结论边界：增量正负混合被如实展示，无稳定改善宣称；交互定义与2×2契约一致。
- 裁切/重叠：b负数标注已放点左侧，-.28不再穿0线；a标签裁切清除，所有文字无遮挡。
- 复读闭环：首轮长标签裁切与零线压字均实际复读关闭。
- 状态：**PASS**。

### result_q1_factorial_contrasts / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\result_q1_factorial_contrasts_grayscale.png`
- 实读UTC：2026-10-18T13:05:23.9685817Z；SHA256：`f27ccdddb37898f92d435a5ca05fc3873a68e5594dc4222722a756ce7c196197`；与最终manifest及结束复核一致。
- 实际观察：val五差值+1.36、+1.68、+.05、+.37、interaction+.32；test+1.51、-.28、+.53、-1.27、interaction-1.80pp。
- 可读性：两panel长interaction标签已换两行且完整可见，数字标注清楚；无乱码或文字裁切。
- 轴/单位：横轴Observed F1 change(pp，即F1百分点)，两panel同约-3.1至2.8并有0线；纵轴五预定义差值。
- 样本n：四臂单seed；val/test各256图，差值从该split pooled F1而来，非重复实验。
- 误差/重复：无区间/误差棒；图注明确single seed、no stability/statistical superiority。
- 彩/灰辨识：圆/菱及逐行直标足够，零线与数值分开；同范围便于对照。
- 范围：全部正负差值点与标注在显示范围内；interaction标签左右边距足。
- 结论边界：增量正负混合被如实展示，无稳定改善宣称；交互定义与2×2契约一致。
- 裁切/重叠：b负数标注已放点左侧，-.28不再穿0线；a标签裁切清除，所有文字无遮挡。
- 复读闭环：首轮长标签裁切与零线压字均实际复读关闭。
- 状态：**PASS**。

### flow_overall_model / color

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\flow_overall_model.png`
- 实读UTC：2026-10-18T13:06:02.5500087Z；SHA256：`39e2ed6e09f3361e19b95ebe7ada0e00736f31767353b40da1d2c5a27bc4ada8`；与最终manifest及结束复核一致。
- 实际观察：synthetic输入与公共/极光无标注恢复，经输入mask、冻结DINOv2+detail/shared decoder，分q1几何G0/G1与q2来源A0/A1，再四臂final1500固定评估。
- 可读性：完整节点轮廓、全部节点文字/箭头和两行图注清楚，无乱码。
- 轴/单位：示意图，无数值轴/单位；不能计入raw/process/result三类配额。
- 样本n：标出四配对臂final1500及score.3/NMS.3/IoU>.5；图注every two steps；无新增真实专家监督。
- 误差/重复：结构图无误差棒/统计推断，不画未测干预或未存几何预测作结果。
- 彩/灰辨识：黑灰低饱和节点，流程语义由文字/箭头决定；全部边界完整。
- 范围：左上输入、左下q1与底部final节点全部缩进可视区，四边闭合完整，未再被axes裁切。
- 结论边界：冻结DINO、两分支前mask、无新专家真实instance标签及无干预测试均有明示。
- 裁切/重叠：三处旧节点裁切已清除；箭头终点连接框边，未穿文字，无节点重叠。
- 复读闭环：首轮三处节点边界裁切均实际彩灰复读关闭。
- 状态：**PASS**。

### flow_overall_model / grayscale

- 路径：`C:\Users\DeepLearningGroup\Desktop\classification\classification\通用视觉与形态迁移_20261018\figures\_preview\flow_overall_model_grayscale.png`
- 实读UTC：2026-10-18T13:06:03.4344157Z；SHA256：`547ecff109e721b9c2d6be4db57b9038ce0057a45381511822184bb8f92781f0`；与最终manifest及结束复核一致。
- 实际观察：synthetic输入与公共/极光无标注恢复，经输入mask、冻结DINOv2+detail/shared decoder，分q1几何G0/G1与q2来源A0/A1，再四臂final1500固定评估。
- 可读性：完整节点轮廓、全部节点文字/箭头和两行图注清楚，无乱码。
- 轴/单位：示意图，无数值轴/单位；不能计入raw/process/result三类配额。
- 样本n：标出四配对臂final1500及score.3/NMS.3/IoU>.5；图注every two steps；无新增真实专家监督。
- 误差/重复：结构图无误差棒/统计推断，不画未测干预或未存几何预测作结果。
- 彩/灰辨识：灰度保持所有节点边界、箭头与文字清楚，无颜色依赖和裁切。
- 范围：左上输入、左下q1与底部final节点全部缩进可视区，四边闭合完整，未再被axes裁切。
- 结论边界：冻结DINO、两分支前mask、无新专家真实instance标签及无干预测试均有明示。
- 裁切/重叠：三处旧节点裁切已清除；箭头终点连接框边，未穿文字，无节点重叠。
- 复读闭环：首轮三处节点边界裁切均实际彩灰复读关闭。
- 状态：**PASS**。

## 可追溯记录

JSON的`records`为最终latest20；`initial_records`完整保留初版20条及原SHA/UTC/不通过观察；`recheck_records`为本轮实际20条（18变化+2未变化额外复读），没有用最终PASS抹去初版问题。`final_hash_verification`逐20当前PNG与最终manifest做结束复核。实际图像服务将多数2160px宽显示为2048px、flow为1747px；仍逐文件审读，不是接触表。此回执仅覆盖视觉/图内科学表述；全量指标独立重算与导出/字体审计由其他P2回执负责。

