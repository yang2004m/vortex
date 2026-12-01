import numpy as np, pandas as pd
from pathlib import Path
R = Path(r"D:\success\AuroraAlign")
M = np.load(R/"results/phase1c/similarity_matrix_120.npy")
lab = pd.read_csv(R/"results/phase1c/text_labels.csv")
M2 = M.copy(); np.fill_diagonal(M2, np.nan)
hub = np.nanmean(M2, axis=1)
lab["mean_cos_to_all"] = hub.round(4)
# per-text discriminability from phase1b
pt = pd.read_csv(R/"results/phase1b/text_per_text.csv")
key = {(r.bank, r.polarity, int(r.idx)): r.discriminability for _, r in pt.iterrows()}
lab["discriminability"] = [key.get((r.bank, r.polarity, int(r.idx)), np.nan) for _, r in lab.iterrows()]
lab = lab.sort_values("mean_cos_to_all", ascending=False)
lab.to_csv(R/"results/phase1c/hub_texts.csv", index=False, encoding="utf-8-sig")
print(lab.head(10)[["bank","polarity","idx","mean_cos_to_all","discriminability","text"]].to_string(index=False, max_colwidth=70))
print()
sub = lab.dropna(subset=["discriminability"])
print("corr(hub, discriminability) =", round(float(sub["mean_cos_to_all"].corr(sub["discriminability"])), 3))
print("mean cos to all: ", round(float(np.nanmean(hub)),3), " min", round(float(np.nanmin(hub)),3), " max", round(float(np.nanmax(hub)),3))
