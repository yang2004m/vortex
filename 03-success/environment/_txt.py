import pandas as pd, textwrap
pd.set_option("display.width",200); pd.set_option("display.max_colwidth",150)
v1=r"D:\success\aurora_morphology_kb\aurora_embedding_texts.csv"
d=pd.read_csv(v1)
print(d.columns.tolist()); print(d.groupby("class_label").size().to_dict())
for lab in ["Vortex","Non-Vortex"]:
    print("="*30, lab)
    for _,r in d[d.class_label==lab].head(14).iterrows():
        print(r["text_id"], "|", str(r["description"])[:130])
v2=r"D:\success\aurora_vortex_grounding_kb_v0.2\embedding_visual_descriptions.csv"
e=pd.read_csv(v2)
print("="*30,"v0.2 positive/hardneg")
for _,r in e[e.grounding_role.isin(["positive_region","hard_negative_region"])].iterrows():
    print(r["text_id"], r["grounding_role"], "|", str(r["description"])[:130])
