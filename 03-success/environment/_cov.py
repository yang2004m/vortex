import pandas as pd
pd.set_option("display.width",240)
s=pd.read_csv(r"D:\success\GeoAurora-VL\results\phase4_proposals\summary.csv")
print(s.round(3).to_string(index=False))
