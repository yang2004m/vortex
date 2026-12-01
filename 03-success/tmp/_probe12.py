import pandas as pd
R=r"D:\success\GeoAurora-VL-v2\results"
s=pd.read_csv(R+r"\phase9_reliability\cv_summary.csv"); print(s.to_string())
r=pd.read_csv(R+r"\phase9_reliability\cv_runs.csv")
e3=r[r.config=="E3_dual_hard"]
print("\nE3 folds:"); print(e3.groupby("fold")[["recall@5_iou0.3","recall@5_iou0.5","mean_best_iou@5","image_fpr","n_pos_images"]].mean().round(4).to_string())
print("\nbase:"); print(r[r.config=="E0_base"].groupby("fold")[["recall@5_iou0.3","mean_best_iou@5"]].mean().round(4).to_string())
print("\npairs:", pd.read_csv(R+r"\phase9_reliability\cv_paired_vs_base.csv").to_string())
d=pd.read_csv(R+r"\phase8_compare\paired_stats.csv"); print("\npaired_stats:"); print(d.to_string())
