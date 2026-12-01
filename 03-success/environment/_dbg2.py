import pandas as pd
p=r"D:\success\aurora_qwen_embedding_study\data\annotations\kb_text_inventory.csv"
df=pd.read_csv(p)
print(df.shape); print(df['kb'].value_counts()); print(df['file'].value_counts()); print(df['role'].value_counts())
print(df.head(3).to_dict('records'))
