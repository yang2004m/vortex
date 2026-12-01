import pandas as pd
pd.set_option("display.width",250)
r=r"D:\success\aurora_qwen_embedding_study\results"
e2=pd.read_csv(r+r"\E2_target_crop\metrics.csv")
sel=e2[(e2.aggregation=="max")&(e2.score_kind=="contrastive")]
print("=== E2 per factor (AUC / balacc) ===")
print(sel.pivot_table(index="strategy",columns="crop_factor",values="test_roc_auc").round(4).to_string())
print(sel.pivot_table(index="strategy",columns="crop_factor",values="test_balanced_accuracy").round(3).to_string())
c=pd.read_csv(r+r"\ablation\cost.csv")
print("\n=== cost ===");print(c.T.to_string())
a=pd.read_csv(r+r"\ablation\ablation.csv")
print("\n=== ablation ===");print(a.to_string(index=False))
p=pd.read_csv(r+r"\ablation\paired_comparisons.csv")
print("\n=== paired (key) ===")
key=p[p.config_a.str.contains("C0")|p.config_b.str.contains("C6")|p.config_a.str.contains("C3_v02_contrastive")|p.config_b.str.contains("D1")|p.config_a.str.contains("C5")]
print(key.to_string(index=False))
