import pandas as pd
pd.set_option("display.width",250)
d=pd.read_csv(r"D:\success\GeoAurora-VL\results\ablations\A2_scales.csv")
print(d[d.split=="test"][["ablation","setting","recall@1_iou0.3","recall@5_iou0.3","recall@5_iou0.5","pointing@1","mean_best_iou@5"]].to_string(index=False))
