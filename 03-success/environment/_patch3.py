from pathlib import Path
import pandas as pd, numpy as np
R=Path(r"D:\success\GeoAurora-VL-v2")
cvp=pd.read_csv(R/"results/phase9_reliability/cv_paired_vs_base.csv").set_index("config")
p=R/"reports/V2_Reliability.md"; t=p.read_text(encoding="utf-8")
old="**读法**：R@5@IoU0.3、Mean Best IoU、Pointing@1 在 5/5 折上一致改善 → 稳健；R@5@IoU0.5 的均值只有 +0.03 左右、跨折标准差 0.06–0.09 → **落在噪声内**；FPR 的均值下降但跨折标准差超过均值本身 → **方向一致但不可宣称显著**。"
new=("**读法**：\n"
     "1. R@5@IoU0.3、Mean Best IoU、Pointing@1 在 5/5 折上一致改善 → **稳健**；\n"
     "2. R@5@IoU0.5 的均值只有 +0.02~+0.04、跨折标准差 0.06–0.09 → **落在噪声内**；\n"
     "3. FPR 在 E3（+困难负样本）上 5/5 折全部下降（均值 −0.228），符号检验 p = (1/2)^5 ≈ 0.031，"
     "方向一致但**幅度方差很大**（std 0.21）；E5（+几何）只有 2/5 折下降。因此“困难负样本改善拒检”"
     "可以弱声明，“几何正则改善拒检”不可以。")
if old in t:
    p.write_text(t.replace(old,new), encoding="utf-8")
    print("reliability patched")
q=R/"reports/V2_Research_Conclusions.md"; s=q.read_text(encoding="utf-8")
s=s.replace("| 拒检（图像级 FPR）改善 | 1.000 → 0.154 | Δ = -0.213 ± 0.243，仅 4/5 折改善 | **方向一致但不稳健** |",
            "| 拒检（图像级 FPR）改善 | 1.000 → 0.252（E3）/ 0.154（E4） | E3: Δ = -0.228 ± 0.210，**5/5 折下降**（符号检验 p≈0.031） | **方向一致，幅度不稳** |")
s=s.replace("f\"**方向一致但未达稳健。** canonical split","**方向一致但幅度不稳。** canonical split")
s=s.replace("f\"{-cvrow('E3_dual_hard','image_fpr')[0]:+.3f}（{5 - cvrow('E3_dual_hard','image_fpr')[2]}/5 折改善），\"",
            "f\"{cvrow('E3_dual_hard','image_fpr')[0]:+.3f}（{-cvrow('E3_dual_hard','image_fpr')[2] + 5}/5 折下降），\"")
q.write_text(s, encoding="utf-8")
print("conclusions patched")
print(cvp[["image_fpr_delta_mean","image_fpr_delta_std","image_fpr_n_folds_improved"]].round(3).to_string())
