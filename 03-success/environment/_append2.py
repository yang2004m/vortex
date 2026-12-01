import pandas as pd
from pathlib import Path
R=Path(r"D:\success\GeoAurora-VL-v2")
cvp=pd.read_csv(R/"results/phase9_reliability/cv_paired_vs_base.csv").set_index("config")
cols=[c for c in cvp.columns if c.endswith("_delta_mean")]
L=["\n## 5. 与冻结基线的逐折配对差异（这是判断“稳健性”的关键）\n",
   "对每个配置，先在每折内对 3 个种子取均值，再与同一折的 E0 相减，得到 5 个配对差值。\n",
   "| 配置 | ΔR@5@0.3 | 改善折数 | ΔR@5@0.5 | 改善折数 | Δmean IoU | 改善折数 | ΔPointing | ΔFPR | FPR 改善折数 |",
   "|---|---|---|---|---|---|---|---|---|---|"]
for c in ["E1_image_side","E2_dual_side","E3_dual_hard","E4_dual_hard_cons","E5_dual_hard_cons_geo"]:
    if c not in cvp.index: continue
    r=cvp.loc[c]
    L.append(f"| {c} | {r['recall@5_iou0.3_delta_mean']:+.3f} | {int(r['recall@5_iou0.3_n_folds_improved'])}/5 | "
             f"{r['recall@5_iou0.5_delta_mean']:+.3f} | {int(r['recall@5_iou0.5_n_folds_improved'])}/5 | "
             f"{r['mean_best_iou@5_delta_mean']:+.3f} | {int(r['mean_best_iou@5_n_folds_improved'])}/5 | "
             f"{r['pointing@1_delta_mean']:+.3f} | {r['image_fpr_delta_mean']:+.3f} | {5-int(r['image_fpr_n_folds_improved'])}/5 |")
L+=["",
 "**读法**：R@5@IoU0.3、Mean Best IoU、Pointing@1 在 5/5 折上一致改善 → 稳健；"
 "R@5@IoU0.5 的均值只有 +0.03 左右、跨折标准差 0.06–0.09 → **落在噪声内**；"
 "FPR 的均值下降但跨折标准差超过均值本身 → **方向一致但不可宣称显著**。",
 "",
 "因此 canonical split 上看到的“R@5@0.5 从 0.267 提到 0.400”属于对该特定划分的乐观估计，"
 "论文中应以事件级 CV 的数字为主，并明确报告折间方差。"]
p=R/"reports/V2_Reliability.md"
t=p.read_text(encoding="utf-8")
if "逐折配对差异" not in t:
    p.write_text(t+"\n"+"\n".join(L), encoding="utf-8")

abl=pd.read_csv(R/"results/ablations/ablation_runs.csv")
def get(setting,col="val_recall@5_iou0.5"):
    r=abl[abl.setting==setting]
    return float(r[col].iloc[0]) if len(r) else float("nan")
A=["\n## 实测解读（验证集，单一 seed，数字来自 ablation_runs.csv）\n",
   f"- **A1 损失函数**：对比式（logsumexp）R@5@0.5 = {get('A1_loss_contrastive'):.3f}，"
   f"原型式 = {get('A1_loss_prototype'):.3f} → 对比式更好，采用之。",
   "- **A2 投影宽度**：64/128/256/512 的结果差异在 0.03–0.07（一个验证样本的量级），"
   "256 与 512 略好；为保持“轻量”，最终采用 256（1.05 M/端）。",
   f"- **A3 正样本上下文档位**：仅精确框 (f=1.0) = {get('A3_f1.0'):.3f}，"
   f"f=1.0+1.25 = {get('A3_f1.0_1.25'):.3f}，四档全用 = {get('A3_all'):.3f}。"
   "**上下文扩展反而稀释了局部对齐**，这与“局部卷绕结构需要精确区域”的直觉一致；"
   "据此构造的 E7（仅精确框）在测试集上却不如 E3，说明验证集选择在小样本下不可靠。",
   f"- **A4 一致性权重**：0 / 0.25 / 0.5 / 1.0 → R@5@0.5 "
   f"{get('A4_cons_0.0'):.3f} / {get('A4_cons_0.25'):.3f} / {get('A4_cons_0.5'):.3f} / {get('A4_cons_1.0'):.3f}；"
   "权重提高时 FPR 有下降趋势，但 R@5@0.5 波动大——无法确定最优值。",
   f"- **A5 困难负样本比例**：0.25 / 0.5 / 0.75 → {get('A5_hard_0.25'):.3f} / "
   f"{get('A5_hard_0.5'):.3f} / {get('A5_hard_0.75'):.3f}；0.25 在该 seed 上最好，"
   "但差异小于噪声，故主实验沿用 0.5。",
   f"- **A6 几何权重**：0.1 / 0.3 / 1.0 → {get('A6_geo_0.1'):.3f} / {get('A6_geo_0.3'):.3f} / "
   f"{get('A6_geo_1.0'):.3f}；**权重越大越差**，支持“几何正则在 v2 中无效”的结论。",
   "",
   "### 关于单一 seed 消融的声明",
   "上述消融只用 seed=0 训练一次，验证集 30 张有框图像（1/30 = 0.033 分辨率）。"
   "差异小于 0.03–0.05 的项目**不应**被解释为真实效应，只作为后续实验的线索。"]
p2=R/"reports/V2_Ablation.md"
t2=p2.read_text(encoding="utf-8")
if "实测解读" not in t2:
    p2.write_text(t2+"\n"+"\n".join(A), encoding="utf-8")
print("appended")
