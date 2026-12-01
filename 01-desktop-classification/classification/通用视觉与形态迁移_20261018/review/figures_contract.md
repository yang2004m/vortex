# 科研图表契约（结果冻结前制定）

本文件按科研可视化技能、chart_selection、flowchart 与 visual_review 规范制定。q1 为几何监督的增量，q2 为普通极光无标注适配的增量。绘图仅用冻结源数据，绘图脚本为 CPU 程序；训练过程退出并由主代理通知后才运行正式导出。

## 已核对的数据与缺口

- 官方 DINOv2 编码器冻结，四臂相同结构、相同初始化和配对检测样本；仅直接几何辅助监督及域恢复来源不同。每臂 1500 optimizer steps，单 seed=2026，不称 epoch，不用 step 波动假装 seed 置信区间。
- 外部清单候选池实际 63 张无标注便利样本：星系 32、台风 31。普通极光适配 eligible pool 为4380张，原 val=1095 张不训练。每臂1500次检测更新，每2步每流辅助batch2：每条辅助流1500次有放回image draws；实际采到的unique图数和各域draws必须从该臂sample_sequence.json的indices核算，不能把pool误写为全部实用覆盖。历史正诊断39图/45框，负组40图，后者是旧非专家图像级筛选，recall/F1未定义。
- runner 不保存几何预测张量，也未执行固定配对干预实验；因此原建议的“几何预测”和“干预一致性”不画、不用空图顶替。恢复损失下降只能说明观察到的训练目标变化，不是定位因果机制证明。
- 图型在读取首轮真实评估成绩之前固定；六例由主代理的 `review/case_selection.json` 冻结，按 namespace:id 的 SHA 最小两例选取，不以成功或失败选例。

## 共用五点契约

1. **核心论点**：每图仅描述表中对应事实，不预写改善或胜出；所有结果均为单种子探索。
2. **证据链**：原始图用实际 manifest/固定无预测采样；过程图用逐 step 原始 history；结果图和案例仅用 final1500、阈值 .3 的正式 evaluation JSON。
3. **版型**：原始、过程、结果各三逻辑图，另一个总体流程图和六个案例板；多面板回答不同证据环节；flow/case 不计三类配额。
4. **后端**：Python/Matplotlib，复用新根冻结 `utils/figure_tools/setup_style.py`、`export_figure.py`、`visual_qa.py`，不修改 utils。无新增模型推理。
5. **导出**：报告通用双栏宽 7.2 in，按内容设高；PNG 300 dpi、PDF TrueType 嵌入、SVG 可编辑文字、灰度预览；每逻辑图配同源 CSV/NPZ、输入及导出 SHA。灰度放 `figures/_preview/`，避免被三类审计当作独立科学图。实际彩灰逐图审读与 pdffonts 由独立代理/主代理完成，程序检查不能代替读图。

## 图型与逐图证据

| ID / 类别 / 问题 | 核心论点与面板证据 | 推荐图型、理由与备选 | 统计口径与边界 |
|---|---|---|---|
| raw_q1_data_composition / raw / q1,q2 | 候选池组成与从日志核算的实际unique/draws | 横向计数点图（对数计数轴）+每流采样表；数量跨度大且非均值；备选分面条形 | pool、actual sampled unique、image draws三者明确区分；公共流按域计数，各臂实际日志核算，不把63张当空间真值或大规模预训练 |
| raw_q1_synthetic_morphology / raw / q1 | 生成器合成框尺度与可见绕转分布 | 框归一面积 ECDF + 目标可见转角直方图；备选箱线+点 | 训练固定128条已曝光样本等距抽取，val/test各256全部；仅生成器概念，非极光必要条件 |
| raw_q2_input_appearance / raw / q1,q2 | 实际重建域与合成域输入亮度、对比度关系 | 平均亮度—RMS对比度散点 + 亮度 ECDF；备选分组箱线+点 | 公共全63、普通极光按SHA最小128、训练合成同上述128；均以RGB224缩放后luma[0,1]计算；不报告代表性、因果或外部域差异推断 |
| process_q1_detection_losses / process / q1,q2 | 四臂定位目标的完整训练路径 | center、10×wh、offset三面板step线图；备选全量点+固定窗中位线 | 原始全1500步淡线+预先固定50步不重叠中位数粗线；没有误差带、未挑best |
| process_q1_geometry_losses / process / q1 | 有直接几何监督的G1臂观察到的几何损失与尾窗分布 | curve/tangent两面板线图 + 最后250步ECDF；备选尾窗stripplot | G0字段0是关闭直接监督，不是几何误差=0；只绘G1；尾窗是step分布，不能当重复实验 |
| process_q2_reconstruction_losses / process / q2 | 同步恢复辅助目标在不同域来源下的训练路径 | public/domain两面板线图 + 最后250step有效更新损失散点；备选ECDF | 只用偶数实际辅助更新，奇数空缺不补0；A0合成/A1普通极光来源注明；尾窗点非独立重复 |
| result_q1_synthetic_localization / result / q1,q2 | 固定阈值下合成val与锁定test的绝对定位指标 | precision/recall/F1点图（两分面）+TP/FP/FN计数表；备选热力表 | 先汇总框数再算指标，比例轴0–1；每域256图；各臂一个观测值，无误差棒/显著性星号 |
| result_q2_historical_diagnostics / result / q1,q2 | 历史39/45定位与40非专家负组误报仅作诊断 | 正组计数堆叠条（TP/FN）与FP/图点图、负组逐图预测数分布；备选点图+表格 | 正组不称新事件盲测，负组无专家实例真值，recall/F1为null，不用于候选/阈值选择 |
| result_q1_factorial_contrasts / result / q1,q2 | 固定2×2消融的观察差值可分解而不能建立稳定优势 | 同一合成val/test上G差值、A差值和交互项的零线点图；备选2×2数表 | G@A0=G1A0−G0A0，G@A1=G1A1−G0A1；A@G0/G1类似；交互=G1A1−G1A0−G0A1+G0A0；单位为F1百分点，无统计不确定性 |
| flow_overall_model / flow / q1,q2 | 已实现的数据流、共享模型、四臂监督开关及固定最终评估 | Matplotlib原生流程图，低饱和节点、实线箭头；不占三类配额 | 冻结DINO、输入前mask、合成定位/几何监督和无标注重建分别标示；未测干预/未保存几何预测不画成输出 |
| case_{group}_{id} / case / q1,q2 | 同一预先固定样本上的原图和四臂预测对应 | 1×5同尺度图板，原图含GT，四臂含同GT与预测；备选2×3留末格给图例 | 原图坐标、GT虚线/预测实线、框score、阈值.3，颜色+线型冗余；负图明确“非专家负组；无专家实例GT”；六图同一排版，示例不代表总体 |

过程图采用线图、ECDF与原始散点，原始图采用计数点图、分布与关系散点，结果图采用指标点图、计数分解与差值点图。共用颜色/marker固定为 G0A0蓝圆、G1A0橙方、G0A1绿三角、G1A1紫菱；线型同时编码，灰度可分。

## 输入冻结与交付路径

准备阶段仅写 `review/figures_*`。`review/figures_build.py --prepare` 只作无预测 EDA，输出固定采样表及 `review/figures_eda.json`，不会写正式 figures/reports。正式 `--render` 要求 `results/pipeline_status.json` 为 `computations_complete_pending_independent_P2`，完整四臂1500-step且screen_model_lock存在；渲染前后复核输入SHA未变。

正式逻辑图主路径 `figures/{id}.{png,pdf,svg}`，灰度 `figures/_preview/{id}_grayscale.png`；每图 CSV/NPZ为 `figures/source/{id}.csv/.npz`。清单 `review/figures_manifest.json` 含 `figures[{id,category,questions,source_files[{path,sha256}],exports[{path,sha256}],color_path,grayscale_path}]`，并记录图注、统计/单位/样本量及程序版面告警。预期16逻辑图、48正式导出、16灰度；最终图数和覆盖以严格审计实际结果为准。
