import pandas as pd
pd.set_option("display.width",250)
r=r"D:\success\GeoAurora-VL\results\phase3_fusion"
m=pd.read_csv(r+r"\fusion_ablation.csv")
print(m[["method","split","recall@1_iou0.3","recall@5_iou0.3","recall@5_iou0.5","recall@5_iou0.75","pointing@1","mean_best_iou@5"]].to_string(index=False))
print("\nselection (top rows):"); print(pd.read_csv(r+r"\fusion_selection_val.csv").sort_values("val_recall@5_iou0.3",ascending=False).head(6).to_string(index=False))
print("\nranking auc:"); print(pd.read_csv(r+r"\ranking_auc.csv").to_string(index=False))
