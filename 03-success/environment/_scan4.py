import pandas as pd
k=r"D:\success\aurora_vortex_grounding_kb_v0.2"
for f in ["embedding_visual_descriptions.csv","grounding_instructions.csv","hard_negative_candidates.csv","curated_v01_core40.csv","morphology_operational_nodes.csv"]:
    df=pd.read_csv(f"{k}\\{f}")
    print("="*20, f, df.shape)
    print(list(df.columns))
    if 'grounding_role' in df: print(df['grounding_role'].value_counts().to_dict())
    if 'text_type' in df: print(df['text_type'].value_counts().to_dict())
