import pandas as pd, numpy as np
d=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\results\E2_target_crop\target_vs_full_comparison.csv")
for st in ["T0","T1_balanced","T2","T3","T3_balanced"]:
    if f"rand_{st}" not in d: continue
    print(f"{st:12s} GTcrop={d[f'crop1.0_{st}'].mean():+.4f} randcrop={d[f'rand_{st}'].mean():+.4f} full={d[f'full_{st}'].mean():+.4f}  GT-rand={np.nanmean(d[f'crop1.0_{st}']-d[f'rand_{st}']):+.4f}")
# text-text similarity diagnostic
import json
te=np.load(r"D:\success\aurora_qwen_embedding_study\embeddings\text\text_embeddings.npy")
ti=pd.read_csv(r"D:\success\aurora_qwen_embedding_study\embeddings\text\text_index.csv")
g=json.load(open(r"D:\success\aurora_qwen_embedding_study\data\texts\text_groups_indexed.json",encoding="utf-8"))
idx={t:i for i,t in enumerate(ti["text_id"])}
for st in ["T0","T1_balanced","T3","T3_balanced"]:
    P=[idx[t] for t in g[st]["positives"]]; N=[idx[t] for t in g[st]["negatives"]]
    S=te@te.T
    wp=S[np.ix_(P,P)]; wn=S[np.ix_(N,N)]; cr=S[np.ix_(P,N)]
    print(f"{st:12s} within-pos={wp[np.triu_indices(len(P),1)].mean():.3f} within-neg={wn[np.triu_indices(len(N),1)].mean():.3f} cross={cr.mean():.3f}")
