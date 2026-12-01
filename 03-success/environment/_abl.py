import pandas as pd
pd.set_option("display.width",250)
for f in ["A1_feature_groups","A2_scales","A3_text_banks","A4_preprocessing","A5_reliability"]:
    d=pd.read_csv(rf"D:\success\GeoAurora-VL\results\ablations\{f}.csv")
    print("=== ",f); print(d.to_string(index=False)); print()
