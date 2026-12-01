import pandas as pd
p=r"D:\success\aurora_qwen_embedding_study\results\E3_patch_localization\eval_per_config.csv"
d=pd.read_csv(p)
cols=["strategy","method","pool","recall@1_iou0.3","recall@5_iou0.3","pointing@1","mean_best_iou@5","test_detection_recall","test_false_positive_rate","test_detection_recall_norm","test_false_positive_rate_norm","test_detection_f1_norm"]
print(d.sort_values("mean_best_iou@5",ascending=False)[cols].head(12).to_string(index=False))
print("---- fusion")
f=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\results\E4_context\eval_fusion.csv")
print(f.sort_values("mean_best_iou@5",ascending=False)[cols].head(10).to_string(index=False))
