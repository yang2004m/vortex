# 最终报告修复与 QA（待后台管线结束后执行）

此文件是执行清单，不代表最终报告已经重建或图表已经完成视觉复核。

## 候选修复及已完成检查

- 候选：`report_results_fixed_candidate.py`；最小差异：`report_results_minimal.patch`。
- 原 `code/report_results.py` SHA256：`606f4d00c4674aa2e191f096b19c85c9bbb5daac8861b8153ee0802415f2fb4f`。
- 候选 SHA256：`b071fd3515a38764c69a297e2969157cb5e49aaab612eff82658d6233596e0ed`。
- 修复 DataFrame 中嵌套来源元数据序列化为 JSON，修正带小数点图名的扩展名拼接，以及复杂度图分组/标签/坐标留白和种子图注形状映射；不改模型、数据、训练参数、指标、筛选条件、统计定义或图表语义。
- 已完成 CPU AST 检查、真实 `complexity_summary.csv` 3 行和 `latency_samples.csv` 300 行 EDA 回归检查；数值列与当前解析器逐值相同，原始来源表不变。
- 已只读打开两张实际导出的 map ablation PNG，验证修正后的路径保留 `0.2_0.5` 全名。未创建新图，未重新生成报告。
- 机器检查记录：`report_candidate_checks.json`。

## 替换与最终重建

1. 等待 `pipeline_status.json` 确认主进程结束，核查训练、三个新 serial 模型评价及结构复杂度各阶段均完成；不在存活管线中替换脚本。
2. 替换前重新核对原脚本与候选的 SHA256；如原脚本已有其他改动，先比较差异，再应用两处最小修复。
3. 在全新 Python 进程使用 `D:/CodexEnvs/classification/python.exe -B` 运行报告生成器。建议输出到新的最终报告目录，避免将旧阶段快照或孤立图文件当成最终结果。报告生成不导入 torch、不训练、不推理，仅 CPU 读取/绘图/权重哈希。
4. 要求 `report_status.json` 中读取/绘图错误为空；复杂度和延迟 EDA 均存在；带小数点的定位图已登记，含其 PNG/PDF/SVG、灰度图、源 CSV 与审计 JSON。
5. 检查结构结果为 4 个 variant × 3 个 seed，共 12 个完成的 100-epoch 运行；best/final 共 24 行已验证指标、8 行聚合指标，每行聚合 n=3。任何缺失均保持明确未完成，不从历史结果填补。
6. 检查不同 checkpoint 和 fixed/predicted 类别策略未混合；保留数据划分限制、任务 3 skipped、AI 场景筛选与全负强弧计算诊断声明。

## 现有工具补验 PDF 字体

现有两套 Python 均未装 `pypdf`、`PyPDF2` 或 `fitz`；Codex 未配置额外 bundled runtime。无需为字体检查新增 Python 包，已找到：

`C:/Program Files/MiKTeX/miktex/bin/x64/pdffonts.exe`

对最终报告每张 PDF 执行该程序，保留完整 stdout/stderr/退出码并单独汇总；要求每种字体为嵌入字体（emb=yes），不得为 Type 3。Matplotlib 字体预期为 CID TrueType；字体名和 subset/unicode 标志均记录。

已有样例读取输出两种 Times New Roman 字体均为 CID TrueType、emb/sub/uni=yes。但该次命令因沙箱阻止 MiKTeX 初始化自身 AppData 缓存而退出码为 1，**该次只可记作“有字体证据，程序整体未通过”**。最终执行时可对这条既有工具的只读 PDF 命令申请允许写自身缓存的受审查执行，不安装包、不修改实验文件；或者采用已可用的等效 PDF 字体检查工具。只有退出码成功且所有字体满足要求才能标记该项完成。

## 实际读图 QA

对最终 manifest 中每张彩色预览及对应灰度图实际查看，逐图记录以下八项；不能以程序 PASS 代替读图：

1. 无乱码、方框和缺失符号。
2. 标题、坐标轴标签、图例及数值无裁切。
3. 文字、刻度、图例与数据无重叠或遮挡。
4. 子图编号位置、字体及排列一致。
5. 子图间距充足，标签与 colorbar 不侵入相邻面板。
6. 彩色可分，灰度下仍可凭线型/marker区分；热图色标和单位明确。
7. 所有真实数据点和误差棒端点完整显示；比例轴起点有合理解释；n、SD、图阈值与 IoU 规则相符。
8. 同变量跨面板颜色、标记、量纲及范围一致；长模型名称、三个 seed 曲线与复杂度行标签重点检查。

发现问题从脚本修改布局，最多三轮渲染复核；不编辑 PNG 上的文字或数据。复核完成后生成 `visual_review.json`，包含每图文件、图文件哈希、查看者、时间、逐项结论及修正记录。再将最终审计/报告中的 AI visual review 状态同步为实际结论；未检查图保持 pending。

导出形式复核：600 DPI PNG 与声明尺寸一致；PDF/SVG 为矢量，可编辑 SVG 文字；无 Type 3 字体；每图源 CSV、图契约与图注齐备。若仍有缺项，明确列出，不能自动判成全部完成。
