from pathlib import Path
import pandas as pd
R=Path(r"D:\success\GeoAurora-VL")
a1=pd.read_csv(R/"results/ablations/A1_feature_groups.csv"); a1t=a1[a1.split=="test"]
a2=pd.read_csv(R/"results/ablations/A2_scales.csv"); a2t=a2[(a2.split=="test")&(a2.ablation=="A2_scale")]
a3=pd.read_csv(R/"results/ablations/A3_text_banks.csv"); a3t=a3[a3.split=="test"]
a4=pd.read_csv(R/"results/ablations/A4_preprocessing.csv")
a5=pd.read_csv(R/"results/ablations/A5_reliability.csv"); a5t=a5[a5.split=="test"]
base=float(a1t[a1t.setting=="drop_none"]["recall@5_iou0.5"].iloc[0])
L=["\n## 实测结论（逐项，来自 results/ablations）\n",
   "### A1 特征组（测试集 R@5 IoU0.5，完整模型 = %.3f）"%base]
for _,r in a1t.sort_values("recall@5_iou0.5",ascending=False).iterrows():
    L.append(f"- {r['setting']}（{int(r['n_features'])} 维）：R@5@0.5 = {r['recall@5_iou0.5']}, "
             f"mean IoU = {r['mean_best_iou@5']}, Pointing = {r['pointing@1']}")
L.append("\n**去掉 turning（转角）反而最好**（R@5@0.5 0.533 vs 完整 0.467，mean IoU 0.496 vs 0.481），"
         "去掉 winding 也略优（0.500 / 0.488）。这直接说明：本项目新增的“涡旋专属”描述符"
         "（转角、卷绕）在本数据上**没有正贡献**，甚至引入噪声。去掉 structure / topology 则明显下降。\n")
L.append("### A2 尺度（几何模型逐尺度训练）")
for _,r in a2t.iterrows():
    L.append(f"- {r['setting']}: R@5@0.3 = {r['recall@5_iou0.3']}, R@5@0.5 = {r['recall@5_iou0.5']}, "
             f"Pointing = {r['pointing@1']}, mean IoU = {r['mean_best_iou@5']}")
L.append("\nmedium(110px) 明显最优，与 oracle IoU 上限（0.585）一致；small(64) 的 IoU0.5 召回仅 0.033，"
         "large(176) 也是 0.033。注意 A2 的几何模型用“该尺度自己的特征表”训练（96 维），"
         "与主表（94 维共享特征）数值略有差异，属正常。\n")
L.append("### A3 文本库（仅语义分数）")
for _,r in a3t.sort_values("recall@5_iou0.3",ascending=False).iterrows():
    L.append(f"- {r['setting']}: R@5@0.3 = {r['recall@5_iou0.3']}, R@5@0.5 = {r['recall@5_iou0.5']}, "
             f"mean IoU = {r['mean_best_iou@5']}")
L.append("\nT0 极简提示最好（0.800 / 0.400），v0.1 次之，v0.2 判别式最差（0.433 / 0.133）。"
         "与上一阶段结论一致：**专业文本库没有带来增益**。\n")
L.append("### A4 预处理")
for _,r in a4.iterrows():
    L.append(f"- {r['setting']}: 区域 AUC = {r['region_auc']}, Balanced Acc = {r['balanced_accuracy']}, "
             f"q_g(真框) = {r['mean_q_g_gt']}, q_g(负) = {r['mean_q_g_neg']}")
L.append("\n三种预处理（背景抑制/CLAHE/去噪）的区域 AUC 在 0.92–0.93 之间，差异 < 0.012，"
         "结论不依赖某一特定预处理。三种变体下 q_g(真框) 都低于 q_g(负)，再次说明 q_g 不是涡旋置信度。\n")
L.append("### A5 可靠性加权")
for _,r in a5t.iterrows():
    L.append(f"- {r['setting']}: R@5@0.3 = {r['recall@5_iou0.3']}, R@5@0.5 = {r['recall@5_iou0.5']}, "
             f"mean IoU = {r['mean_best_iou@5']}")
L.append("\n可靠性加权（λ=0.5/1.0）使 R@5@0.3 从 0.933 降到 0.767/0.800，IoU0.5 从 0.467 降到 0.267。"
         "**可靠性感知融合是负向的**，与 q_g 与涡旋性负相关的发现一致。")
p=R/"reports/Ablation_Study.md"
t=p.read_text(encoding="utf-8")
if "实测结论（逐项" not in t:
    p.write_text(t+"\n"+"\n".join(L), encoding="utf-8")
print("ok")
