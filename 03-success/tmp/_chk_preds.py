import pandas as pd, numpy as np
W = r"D:\success\predict_boxes_all_schemes\preds"
for spl in ("A","B"):
    p = f"{W}\\AuroraAlign-MSP_{spl}.csv"
    df = pd.read_csv(p)
    print("==", p, df.shape)
    print(" columns:", list(df.columns))
    print(" scheme/split uniques:", df.scheme.unique(), df.split.unique(), "seed", df.seed.unique())
    n = df.groupby("image_id").size()
    print(" images:", len(n), "| rows/image min/max:", int(n.min()), int(n.max()), "| ranks ok:",
          bool((df.sort_values(['image_id','rank']).groupby('image_id')['rank'].apply(lambda s: list(s)==list(range(1,len(s)+1)))).all()))
    print(" fold values:", sorted(df.fold.unique()), "| rank1 count:", int((df['rank']==1).sum()))
    print(" scores finite:", bool(np.isfinite(df.score).all()), "| score range", round(float(df.score.min()),4), round(float(df.score.max()),4))
    print(" image_score == rank1 score:", bool(np.allclose(df[df['rank']==1].set_index('image_id').image_score,
                                                            df[df['rank']==1].set_index('image_id').score)))
    print(" boxes ordered x0<x1,y0<y1:", bool(((df.x1>df.x0)&(df.y1>df.y0)).all()))
    if spl=="B":
        print(df[df['rank']==1][['image_id','x0','y0','x1','y1','score']].to_string(index=False))
