import pandas as pd, numpy as np, json
for split in ("A","B"):
    p = rf"D:\success\predict_boxes_all_schemes\preds\AuroraAlign-ECPR_{split}.csv"
    d = pd.read_csv(p)
    print("=== ", split, d.shape, d.columns.tolist())
    print(d.head(6).to_string())
    print("images:", d.image_id.nunique(), "rows/img:", d.groupby("image_id").size().value_counts().to_dict())
    print("rank set:", sorted(d["rank"].unique()), "folds:", d.fold.value_counts().to_dict(), "scheme:", d.scheme.unique())
    # score monotone decreasing within image?
    bad = 0
    for iid, g in d.groupby("image_id"):
        s_ = g.sort_values("rank").score.to_numpy()
        if np.any(np.diff(s_) > 1e-9): bad += 1
        if abs(g.image_score.iloc[0] - s_[0]) > 1e-9: bad += 1
    print("images with non-monotone score or image_score!=top1:", bad)
    print("score range:", float(d.score.min()), float(d.score.max()))
j = json.load(open(r"D:\success\predict_boxes_all_schemes\reports\_ecpr_checks.json", encoding="utf-8"))
print("\nchecks json keys:", list(j.keys()))
print("setB:", {k: v for k, v in j["setB"].items() if k not in ("per_image_top1","windows_per_image")})
print("setB windows_per_image:", j["setB"].get("windows_per_image"))
print("setB top1:", json.dumps(j["setB"].get("per_image_top1"), ensure_ascii=False)[:900])
