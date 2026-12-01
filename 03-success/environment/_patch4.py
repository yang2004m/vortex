from pathlib import Path
R=Path(r"D:\success\GeoAurora-VL-v2")
q=R/"reports/V2_Research_Conclusions.md"; s=q.read_text(encoding="utf-8")
old_start=s.find("### Q4 困难负样本训练是否提高拒检能力？")
old_end=s.find("### Q5")
new=("### Q4 困难负样本训练是否提高拒检能力？\n"
     "\n"
     "**方向一致，幅度不稳。** canonical split：FPR 0.317（E2）→ 0.252（E3）；事件级 CV 上 E3 的 FPR 在 **5/5 折**\n"
     "全部下降（均值 −0.228，符号检验 p ≈ 0.031），但跨折标准差 0.21，与均值同量级。\n"
     "困难负样本只取自**可靠**的非涡旋整图，标签本身没有问题；不稳定来自测试集负样本事件太少（每折约 30–56 张）。\n"
     "因此可以写“困难负样本使拒检方向一致地变好”，不能写“显著提升”。\n"
     "\n")
if old_start>0 and old_end>old_start:
    s=s[:old_start]+new+s[old_end:]
    q.write_text(s, encoding="utf-8")
    print("patched file")
# patch the writer too
w=R/"experiments/write_v2_reports.py"; t=w.read_text(encoding="utf-8")
t=t.replace('''        f"**方向一致但未达稳健。** canonical split：FPR {summ.loc['E2_dual_side','image_fpr_mean']:.3f} → "
         f"{summ.loc['E3_dual_hard','image_fpr_mean']:.3f}；事件级 CV 上 E3 的 FPR 变化 "
         f"{-cvrow('E3_dual_hard','image_fpr')[0]:+.3f}（{5 - cvrow('E3_dual_hard','image_fpr')[2]}/5 折改善），"
         "跨折标准差与均值同量级。困难负样本只取自可靠的非涡旋整图，标签本身没有问题，"
         "问题在于测试集的负样本事件太少。\\n",''','''        f"**方向一致，幅度不稳。** canonical split：FPR {summ.loc['E2_dual_side','image_fpr_mean']:.3f} → "
         f"{summ.loc['E3_dual_hard','image_fpr_mean']:.3f}；事件级 CV 上 E3 的 FPR 在 5/5 折全部下降"
         f"（均值 {cvrow('E3_dual_hard','image_fpr')[0]:+.3f}，符号检验 p≈0.031），"
         f"但跨折标准差 {cvrow('E3_dual_hard','image_fpr')[1]:.3f} 与均值同量级。"
         "困难负样本只取自可靠的非涡旋整图，标签本身没有问题；不稳定来自测试集负样本事件太少。\\n",''')
w.write_text(t, encoding="utf-8")
print("patched writer")
