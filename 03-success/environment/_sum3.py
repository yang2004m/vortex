import pandas as pd, numpy as np
r=r"D:\success\aurora_qwen_embedding_study"
p=pd.read_csv(r+r"\results\E3_patch_localization\eval_per_image.csv")
b=p[(p.strategy=="T0")&(p.method=="A_pos_max")&(p.pool=="medium")]
b=b.sort_values("best_iou@5")
print("worst 8:\n", b.head(8)[["image_id","best_iou@5","top1_iou","pointing@1","top1_score","group"]].to_string(index=False))
print("best 6:\n", b.tail(6)[["image_id","best_iou@5","top1_iou","pointing@1","top1_score"]].to_string(index=False))
print("pointing@1 overall:", round(b["pointing@1"].mean(),3), " top1_iou>0.5:", round((b.top1_iou>=0.5).mean(),3))
ev=pd.read_csv(r+r"\results\E3_patch_localization\eval_per_config.csv")
print("\nT0 A_pos_max pools:")
print(ev[(ev.strategy=="T0")&(ev.method=="A_pos_max")][["pool","recall@1_iou0.3","recall@5_iou0.3","recall@5_iou0.5","pointing@1","mean_best_iou@5"]].round(3).to_string(index=False))
print("\nIoU 0.3 vs 0.5 for best:", ev[(ev.strategy=="T0")&(ev.method=="A_pos_max")&(ev.pool=="medium")][["recall@1_iou0.5","recall@5_iou0.5"]].round(3).to_string(index=False))
