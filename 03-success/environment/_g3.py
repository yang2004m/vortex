import pandas as pd, numpy as np
pd.set_option("display.width",240)
d=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase1_geometry\geometry_features_regions.csv")
w=[c for c in d.columns if c.startswith("winding_") or c.startswith("kappa_") or c.startswith("turning_")]
print(d.groupby("set")[w].mean().round(3).T.to_string())
