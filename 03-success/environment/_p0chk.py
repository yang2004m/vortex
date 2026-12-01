import pandas as pd, json
pd.set_option("display.width",250)
r=r"D:\success\GeoAurora-VL\results\phase0"
m=pd.read_csv(r+r"\baseline_metrics.csv")
t=m[m.split=="test"]
print(t[["config","scale_pool","n","recall@1_iou0.3","recall@5_iou0.3","recall@5_iou0.5","recall@5_iou0.75","pointing@1","mean_best_iou@5"]].to_string(index=False))
a=json.load(open(r+r"\eval_audit_tables.json",encoding="utf-8"))
print(json.dumps({k:a[k] for k in ["split_sizes","split_class","negative_pool_used_for_FPR","negative_pool_total"]},indent=1))
print({k:v for k,v in a["image_level_detection"].items() if not isinstance(v,list)})
print(a["E1_T1balanced_max"])
o=pd.read_csv(r+r"\proposal_oracle.csv")
print(o.groupby(["scale","patch_size"])["oracle_iou"].agg(["count","mean","median","max"]).round(4))
