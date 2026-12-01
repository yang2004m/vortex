from pathlib import Path
p = Path(r"D:\success\AuroraAlign-SP\experiments\write_report_phase0.py")
s = p.read_text(encoding="utf-8")
# fz / img_frozen / img_adapt are row Series -> plain float
for key in ['spec_cent_eff_rank_mean', 'pos_pos_cos_mean_mean', 'class_fisher_ratio_mean']:
    s = s.replace(f'float(fz["{key}"].iloc[0])', f'float(fz["{key}"])')
    s = s.replace(f"float(fz['{key}'].iloc[0])", f"float(fz['{key}'])")
s = s.replace('float(img_frozen["spec_cent_eff_rank_mean"].iloc[0])', 'float(img_frozen["spec_cent_eff_rank_mean"])')
s = s.replace('float(img_adapt["spec_cent_eff_rank_mean"].iloc[0])', 'float(img_adapt["spec_cent_eff_rank_mean"])')
p.write_text(s, encoding="utf-8")
print("ok")
