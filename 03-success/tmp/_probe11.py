import pandas as pd
W=r"D:\success\predict_boxes_all_schemes"
d=pd.read_csv(W+r"\preds\GeoAurora-VL_A.csv")
print(d.shape, d.image_id.nunique(), d.groupby("image_id").size().value_counts().to_dict())
print("folds:", d.groupby("image_id").fold.first().value_counts().sort_index().to_dict())
print("splits:", d.split.unique(), "seed:", d.seed.unique())
print(d.head(6).to_string())
print("score range:", d.score.min(), d.score.max(), "image_score monotone:", bool((d.groupby("image_id").score.first()==d.groupby("image_id").image_score.first()).all()))
