import pandas as pd
p = r"D:\success\AuroraAlign-MSP\results\phase4\runs_all.csv"
df = pd.read_csv(p)
a7 = df[df.method=="A7"][["fold","seed","n_pos_images","recall@1_iou0.3","recall@5_iou0.3","recall@5_iou0.5","mean_best_iou@5","fpr","region_auc"]]
print(a7.to_string(index=False))
print()
for k in ["recall@1_iou0.3","recall@5_iou0.3","recall@5_iou0.5","mean_best_iou@5","fpr","region_auc"]:
    print(k, "mean15=%.4f"%a7[k].mean(), "std15=%.4f"%a7[k].std(ddof=0), "mean-per-seed-of-5foldmean=%.4f"%a7.groupby("seed")[k].mean().mean())
print()
print("counts per method:", df.method.value_counts().to_dict())
