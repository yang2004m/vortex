import pandas as pd, json, numpy as np
r=r"D:\success\aurora_qwen_embedding_study"
s={k:pd.read_csv(f"{r}/data/splits/{k}.csv") for k in ["val","test"]}
print("splits:", {k:(len(v), v.label.value_counts().to_dict()) for k,v in s.items()})
a=pd.read_csv(f"{r}/data/annotations/annotated_images.csv")
print("box area frac mean:", round(a.box_area_frac.mean(),4))
print("fov_r mean:", round(a.fov_r.mean(),2), "fov_valid_frac mean:", round(a.fov_valid_frac.mean(),3))
print("pos dates:", a.date_group.replace("",np.nan).nunique())
n=pd.read_csv(f"{r}/data/annotations/negative_images.csv"); print("neg dates:", n.date_group.nunique())
e1=pd.read_csv(f"{r}/results/E1_full_image/metrics.csv")
m=e1[(e1.aggregation=="max")]
print(m[["strategy","score_kind","test_roc_auc","test_pr_auc","test_balanced_accuracy","test_f1","test_sensitivity","test_specificity"]].round(3).to_string(index=False))
ev=pd.read_csv(f"{r}/results/E3_patch_localization/eval_per_config.csv")
c=["strategy","method","pool","recall@1_iou0.3","recall@1_iou0.5","recall@3_iou0.3","recall@5_iou0.3","recall@5_iou0.5","pointing@1","mean_best_iou@5"]
print(ev.sort_values("mean_best_iou@5",ascending=False)[c].head(8).round(3).to_string(index=False))
f=pd.read_csv(f"{r}/results/E4_context/eval_fusion.csv")
print(f[["strategy"]+ [x for x in ["method","recall@1_iou0.3","recall@5_iou0.3","pointing@1","mean_best_iou@5"] if x in f]].round(3).to_string(index=False))
g=pd.read_csv(f"{r}/results/E3_patch_localization/group_breakdown.csv"); print(g.to_string(index=False))
