import pandas as pd
d=pd.read_csv(r"D:\success\GeoAurora-VL-v2\data\regions\regions.csv")
print(d.groupby("role")[["q_g","winding_M2","winding_valid"]].apply(lambda g: pd.Series({"n":len(g),"qg_mean":g.q_g.mean(),"n_valid":g.winding_valid.sum()})).round(3).to_string())
print("\npos f=1.0 qg notna:", d[(d.role=="positive")&(d.factor==1.0)].q_g.notna().sum(), "/150")
print("neg qg notna:", d[d.role=="negative"].q_g.notna().sum(), "/204")
