import pandas as pd
r=r"D:\success\aurora_qwen_embedding_study"
e2=pd.read_csv(r+r"\results\E2_target_crop\metrics.csv")
s=e2[(e2.aggregation=="max")&(e2.score_kind=="contrastive")&(e2.crop_factor.astype(float)==1.0)]
print(s[["strategy","test_roc_auc","test_roc_auc_ci95_low","test_roc_auc_ci95_high","test_pr_auc","test_balanced_accuracy","test_f1","test_sensitivity","test_specificity","n_test"]].round(3).to_string(index=False))
e1=pd.read_csv(r+r"\results\E1_full_image\metrics.csv")
print(e1[(e1.strategy.isin(["T1","T4"]))].head())
