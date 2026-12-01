import pandas as pd, numpy as np
pd.set_option("display.width",240)
d=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase1_geometry\geometry_features_regions.csv")
print(d.shape, d.set.value_counts().to_dict())
print("q_g by set:"); print(d.groupby("set")["q_g"].describe().round(3).to_string())
cols=["winding_abs_W","kappa_mean_s2","kappa_max_s2","turning_abs_sum","topo_n_endpoints","struct_coverage","geom_ok"]
print(d.groupby("set")[cols].mean().round(3).to_string())
print("nan counts top:", d.isna().sum().sort_values(ascending=False).head(6).to_dict())
