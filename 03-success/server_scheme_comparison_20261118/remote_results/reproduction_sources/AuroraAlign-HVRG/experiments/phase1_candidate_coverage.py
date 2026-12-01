"""Fold-specific proposal selection; only inner-validation GT selects N/strategy."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import P,ensure_dirs,load_config,save_csv,save_json
from hvrg_utils.protocol import PROTOCOL,uniform_proposals
from data.bundle import load_bundle
from models.d8 import fold_scores
from evaluation.metrics import iou
from proposals.selection import select_s0,select_s1,select_s2,select_s3,select_s4
OUT=P()['out_results']/'phase1'
STRATEGIES=dict(S0=select_s0,S1=select_s1,S2=select_s2,S3=select_s3,S4=select_s4)


def select_budget(table, full_coverage, tolerance=.05):
    # Stable preference for a smaller pool; ties between strategies use name order.
    for n,g in table.groupby('budget',sort=True):
        winner=g.sort_values(['coverage','strategy'],ascending=[False,True]).iloc[0]
        if winner.coverage>=full_coverage-tolerance:return int(n),str(winner.strategy)
    winner=table.sort_values(['coverage','budget','strategy'],ascending=[False,True,True]).iloc[0]
    return int(winner.budget),str(winner.strategy)


def main():
    p=ensure_dirs();OUT.mkdir(parents=True,exist_ok=True)
    data=load_bundle(with_candidates=True);cand=data.candidates;cfg=load_config('proposal_selection')
    budgets=list(map(int,cfg['budgets']));proposals=[];oracles=[];selections=[];ablations=[]
    fold_of=dict(zip(data.man.image_id,data.man.outer_fold))
    for fold in sorted(data.inner):
        scores=fold_scores(cand,fold)
        val_events=data.inner[fold][1]
        validation=set(data.man.loc[(data.man.outer_fold!=fold)&data.man.date_group.astype(str).isin(val_events),'image_id'])
        test=set(data.man.loc[data.man.outer_fold==fold,'image_id'])
        if not validation or validation&test:raise ValueError('Invalid inner/test split')
        prepared={};cv=[];full=[]
        for iid in cand.images():
            rows=cand.rows(iid);order=np.argsort(-scores[rows],kind='stable');rows=rows[order]
            sub=cand.idx.iloc[rows];boxes=sub[['xmin','ymin','xmax','ymax']].to_numpy(float)
            scales=sub.scale.to_numpy();s=scores[rows];prepared[iid]=(rows,boxes,scales,s)
            if iid not in data.gt:continue
            ov=np.array([max(iou(b,g) for g in data.gt[iid]) for b in boxes])
            role='inner_val' if iid in validation else 'test' if iid in test else 'inner_train'
            if iid in validation:full.append(float(ov.max()>=.5))
            for n in budgets:
                for name,fn in STRATEGIES.items():
                    sel=fn(boxes,s,scales,n,cfg);best=float(ov[sel].max())
                    entry=dict(evaluation_fold=fold,image_id=iid,role=role,budget=n,strategy=name,oracle_iou=best,coverage=float(best>=.5),coverage075=float(best>=.75),best_patch_id=str(cand.idx.iloc[rows[sel[int(np.argmax(ov[sel]))]]].patch_id))
                    oracles.append(entry)
                    if iid in validation:cv.append(entry)
            oracles.append(dict(evaluation_fold=fold,image_id=iid,role=role,budget='full',strategy='full',oracle_iou=float(ov.max()),coverage=float(ov.max()>=.5),coverage075=float(ov.max()>=.75),best_patch_id=str(cand.idx.iloc[rows[int(np.argmax(ov))]].patch_id)))
        if not full:raise ValueError('No positive inner-validation images')
        table=pd.DataFrame(cv).groupby(['budget','strategy'],as_index=False).coverage.mean()
        n,strategy=select_budget(table,float(np.mean(full)))
        ablations.extend(table.assign(evaluation_fold=fold).to_dict('records'))
        selections.append(dict(evaluation_fold=fold,budget=n,strategy=strategy,selection_images=sorted(validation),full_coverage=float(np.mean(full)),protocol=PROTOCOL))
        for iid,(rows,boxes,scales,s) in prepared.items():
            for rank,j in enumerate(STRATEGIES[strategy](boxes,s,scales,n,cfg),1):
                b=boxes[j]
                proposals.append(dict(evaluation_fold=fold,image_id=iid,fold=int(fold_of[iid]),budget=n,strategy=strategy,rank=rank,patch_id=cand.idx.iloc[rows[j]].patch_id,xmin=b[0],ymin=b[1],xmax=b[2],ymax=b[3],d8_score=float(s[j]),scale=scales[j],protocol=PROTOCOL))
    props=uniform_proposals(pd.DataFrame(proposals));save_csv(p['out_proposals']/'proposals_selected.csv',props)
    O=pd.DataFrame(oracles);save_csv(OUT/'topN_oracle_rows.csv',O)
    te=O[(O.role=='test')&(O.strategy.isin(['S0','full']))]
    summary=te.groupby('budget',as_index=False,sort=False).agg(n=('image_id','size'),mean_topn_oracle=('oracle_iou','mean'),coverage0_5=('coverage','mean'),coverage0_75=('coverage075','mean'))
    save_csv(OUT/'topN_oracle.csv',summary)
    save_csv(OUT/'proposal_selection_ablation.csv',ablations)
    save_json(OUT/'selection.json',dict(protocol=PROTOCOL,fold_selections=selections,selection_scope='each outer fold inner validation only; same D8 checkpoint for all its splits'))
    (p['out_reports']/'candidate_oracle_analysis.md').write_text('# 修正协议候选审计\n\n每个外层折使用本折D8检查点对训练/验证/测试重新评分。预算和策略仅由本折内层验证图像选择，所有图像不分类别使用相同预算。\n\n'+summary.to_string(index=False)+'\n\n这些是候选覆盖上限，不是重排序性能；完整协议尚需有效描述。',encoding='utf-8')
    print('PHASE1_V2_OK',len(props),'proposal rows across outer-fold contexts')

if __name__=='__main__':main()
