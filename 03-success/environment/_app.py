import pandas as pd, sys
from pathlib import Path
R=Path(r"D:\success\GeoAurora-VL")
conf=pd.read_csv(R/"results/phase3_fusion/confound_controls.csv")
sel=pd.read_csv(R/"results/phase3_fusion/fusion_selection_val.csv")
pcorr=pd.read_csv(R/"results/phase3_fusion/partial_correlation.csv")
ab=pd.read_csv(R/"results/phase3_fusion/fusion_ablation.csv")
t=conf[conf.split=="test"]
def row(m,col): 
    r=t[t.method==m]
    return "-" if r.empty else r[col].iloc[0]
L=["\n## 7. 混淆控制：几何分支到底学到了什么（Phase 4b）\n",
   "几何分支在同一批候选上把 R@5(IoU0.5) 从 0.20 提到 0.47，必须检验这不是“检测亮的弧结构”或“检测中心位置”。",
   "为此在**完全相同的候选与测试集**上比较 6 种打分：\n",
   "| 打分 | 图内排序 AUC | 结构匹配 AUC | 前10结构窗 AUC | R@5@0.3 | R@5@0.5 | Pointing@1 | mean IoU@5 |",
   "|---|---|---|---|---|---|---|---|"]
for m in ["SemanticOnly","StructureAmountOnly","CenterPriorOnly","CenterStructureOnly","GeometryOnly","LinearFusion_a0.75"]:
    L.append(f"| {m} | {row(m,'within_image_auc_all')} | {row(m,'within_image_auc_structure_matched')} | "
             f"{row(m,'within_image_auc_top10_structure')} | {row(m,'recall@5_iou0.3')} | {row(m,'recall@5_iou0.5')} | "
             f"{row(m,'pointing@1')} | {row(m,'mean_best_iou@5')} |")
L += ["",
 "- `CenterPriorOnly`：只用“窗口中心到图像中心的距离”（与涡旋完全无关的先验）。",
 "- `StructureAmountOnly`：6 个“这里有多少结构”的特征（覆盖率、骨架长度、SNR、密度、κ_max、亮度）。",
 "- `CenterStructureOnly`：中心距离 + 上述 5 个结构量（共 5 维）的逻辑回归。",
 "- `GeometryOnly`：完整 98 维 AGSE 特征。",
 "",
 "**结论**：",
 f"1. 中心先验单独就有 R@5@0.5 = {row('CenterPriorOnly','recall@5_iou0.5')}，"
 f"说明数据本身存在强中心偏置；这一点在 `Baseline_Audit_Report.md` §2 中已量化。",
 f"2. 中心 + 结构量（5 维）达到 R@5@0.3 = {row('CenterStructureOnly','recall@5_iou0.3')}、"
 f"R@5@0.5 = {row('CenterStructureOnly','recall@5_iou0.5')}、mean IoU = {row('CenterStructureOnly','mean_best_iou@5')}，"
 f"与完整 98 维几何（{row('GeometryOnly','recall@5_iou0.3')} / {row('GeometryOnly','recall@5_iou0.5')} / "
 f"{row('GeometryOnly','mean_best_iou@5')}）**相当甚至略好**。",
 "3. 因此：**本实验无法证明曲率/卷绕/拓扑等涡旋专属形态描述符提供了超出“结构量 + 位置先验”的判别力**。"
 "几何分支的有效性主要来自它同时编码了“此处有连贯亮结构”和“结构位于窗口中心”。",
 f"4. 偏相关：几何分数与 IoU(GT) 的 Spearman 相关在控制结构覆盖率后为 "
 f"{pcorr.iloc[0]['partial_controlling_struct_coverage']}，控制亮度后为 {pcorr.iloc[0]['partial_controlling_img_std']}。",
 "",
 "### 泄漏审计",
 "融合代码最初把标签列误纳入特征矩阵，导致图内 AUC=1.000 的假象；"
 "改为白名单特征并加断言后，AUC 降至 0.956。**本报告所有数字均为修正后结果。**",
 "",
 "## 8. Gate 2 判定\n",
 "- 固定候选集上：几何分支显著优于语义分支（R@5@0.5 0.20 → 0.47，Pointing 0.50 → 0.57，mean IoU 0.33 → 0.48）。",
 "- **但语义—几何融合没有优于几何单分支**：验证集把 α 选到 0.25，测试集 R@5@0.3 与几何单分支持平（0.933），"
 "R@5@0.5 同为 0.467，mean IoU 略低（0.477 vs 0.481）。",
 "- 可靠性加权（λ·q_g）显著更差（R@5@0.3 0.767），与 Phase 2 的发现一致：真涡旋的 q_g 反而更低。",
 "- **Gate 2：部分通过**。融合在“语义 vs 几何”意义上没有增益；真正的收益来自几何分支本身，"
 "而几何分支的增益又有相当部分可由结构量与中心先验解释。"]
(R/"reports/Fusion_Experiment_Report.md").write_text(
    (R/"reports/Fusion_Experiment_Report.md").read_text(encoding="utf-8")+"\n"+"\n".join(L), encoding="utf-8")
print("appended")
