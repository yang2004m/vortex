import pandas as pd
r=r"D:\success\aurora_qwen_embedding_study"
t=pd.read_csv(r+r"\data\texts\t1_v01_core.csv")
print(t[t.text_id.isin(["T1_T020","T1_T012","T1_T016","T1_T001"])][["text_id","polarity","text"]].to_string(index=False))
