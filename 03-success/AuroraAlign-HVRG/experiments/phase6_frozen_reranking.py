"""Corrected frozen H0-H11: identical pools, train-fitted scales, inner-only tuning."""
import os,json,sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from hvrg_utils.common import P,ensure_dirs,load_config,save_csv,save_json
from hvrg_utils.protocol import PROTOCOL,Calibration,uniform_proposals,require_caption_table,derangement,digest
from data.bundle import load_bundle
from models.d8 import fold_scores
from evaluation.reranking import evaluate,choose_lambda,summarize
from evaluation.metrics import cluster_bootstrap
OUT=P()['out_results']/'phase6'
METHODS=['H0','H1','H2','H3','H4','H5','H6','H7','H8','H9','H10','H11']


def load_inputs(p,data):
    G=pd.read_csv(p['out_global']/'global_captions.csv');W=pd.read_csv(p['out_patch']/'patch_captions.csv')
    require_caption_table(G,'global_description');require_caption_table(W,'local_description')
    meta=json.loads((p['out_caption_emb']/'meta.json').read_text())
    if meta.get('protocol')!=PROTOCOL or meta.get('patch_caption_sha256')!=digest(W.to_dict('records')) or meta.get('global_caption_sha256')!=digest(G.to_dict('records')):raise ValueError('Stale or legacy caption embeddings')
    if meta.get('science',{}).get('sha256')!=digest(data.tman.to_dict('records')):raise ValueError('Scientific text bank changed')
    T=np.load(p['out_caption_emb']/'science_emb.npz',allow_pickle=False)
    if list(T['ids'])!=list(data.tman.text_id.astype(str)):raise ValueError('Scientific text ID order mismatch')
    pos,neg=data.pos_cols,data.neg_cols
    if not len(pos) or not len(neg):raise ValueError('Missing text polarity metadata')
    def margin(e):return np.asarray(e)@T['emb'][pos].mean(0)-np.asarray(e)@T['emb'][neg].mean(0)
    E={};D={}
    for cond in ['L','C','H','H9']:
        z=np.load(p['out_caption_emb']/f'patch_{cond}_emb.npz',allow_pickle=False)
        sub=W[W.condition==cond]
        if list(z['keys'])!=list(sub.key):raise ValueError('Stale '+cond+' caption index')
        keys=list(zip(z['evaluation_fold'].astype(int),z['image_id'].astype(str),z['proposal_id'].astype(str))) if cond=='H9' else list(zip(z['image_id'].astype(str),z['proposal_id'].astype(str)))
        if len(keys)!=len(set(keys)):raise ValueError('Duplicate embeddings')
        E[cond]=dict(zip(keys,z['emb']));D[cond]={k:float(v) for k,v in zip(keys,margin(z['emb']))}
    z=np.load(p['out_caption_emb']/'global_emb.npz',allow_pickle=False)
    global_scores={str(i):float(v) for i,v in zip(z['ids'],margin(z['emb']))}
    return W,E,D,global_scores,float(margin(T['generic'])),margin


def build_fold(data,props,fold,D,global_scores,generic,margin):
    cand=data.candidates;idx=cand.idx;scores=fold_scores(cand,fold)
    tr_ev,va_ev=data.inner[fold]
    man=data.man;tr=sorted(man.loc[(man.outer_fold!=fold)&man.date_group.astype(str).isin(tr_ev),'image_id'])
    va=sorted(man.loc[(man.outer_fold!=fold)&man.date_group.astype(str).isin(va_ev),'image_id'])
    te=sorted(man.loc[man.outer_fold==fold,'image_id'])
    if set(tr)&set(va) or set(tr+va)&set(te):raise ValueError('Split overlap')
    by_key={(str(r.image_id),str(r.patch_id)):int(j) for j,r in idx.iterrows()}
    pool={};pid={}
    for iid,g in props[props.evaluation_fold==fold].groupby('image_id'):
        g=g.sort_values('rank');pool[iid]=np.array([by_key[(iid,str(k))] for k in g.patch_id],int)
        pid[iid]=list(g.patch_id.astype(str))
        for cond in D:
            for key in [(fold,iid,k) if cond=='H9' else (iid,k) for k in pid[iid]]:
                if key not in D[cond]:raise ValueError('Missing caption '+str((cond,key)))
    if set(pool)!=set(tr+va+te):raise ValueError('Candidate/image split coverage mismatch')
    # Both score distributions fitted ONLY on the inner-training images.
    train_rows=np.concatenate([cand.rows(iid) for iid in tr])
    base_cal=Calibration().fit(scores[train_rows])
    desc_cal={c:Calibration().fit([D[c][(fold,iid,k) if c=='H9' else (iid,k)] for iid in tr for k in pid[iid]]) for c in D}
    global_cal=Calibration().fit([global_scores[iid] for iid in tr])
    shuffle={}
    for images in [tr,va,te]:shuffle.update(derangement(images))
    rng=np.random.default_rng(20261115+int(os.environ.get('HVRG_SEED','0')))
    random={}
    for iid in sorted(pool):
        e=rng.normal(size=(len(pool[iid]),data.text_t.shape[1]));e/=np.linalg.norm(e,axis=1,keepdims=True)
        random[iid]=margin(e)
    generic_cal=Calibration().fit([generic])
    random_cal=Calibration().fit(np.concatenate([random[iid] for iid in tr]))
    def score_map(images,method,lam,setting):
        result={}
        for iid in images:
            allrows=cand.rows(iid);rows=pool[iid]
            base=dict(zip(allrows,base_cal.transform(scores[allrows])))
            if method=='H1':base={r:s+float(global_cal.transform(global_scores[iid])) for r,s in base.items()}
            if method in ['H2','H3','H4','H5','H6','H7','H8','H9','H10','H11']:
                cond={'H2':'L','H3':'C','H4':'H','H5':'L','H6':'C','H7':'H','H8':'H','H9':'H9'}.get(method)
                if method=='H8':donor=shuffle[iid];raw=np.array([D['H'][(donor,k)] for k in pid[donor]])
                elif method=='H10':raw=np.full(len(rows),generic)
                elif method=='H11':raw=random[iid]
                else:raw=np.array([D[cond][(fold,iid,k) if cond=='H9' else (iid,k)] for k in pid[iid]])
                cal=random_cal if method=='H11' else generic_cal if method=='H10' else desc_cal[cond]
                delta=cal.transform(raw)
                if method in ['H2','H3','H4']:base={int(r):float(v) for r,v in zip(rows,delta)}
                else:
                    for r,v in zip(rows,delta):base[int(r)]+=lam*float(v)
            # Undescribed candidates retain the same train-calibrated D8 score.
            if setting=='A':base={int(r):base[int(r)] for r in rows}
            result[iid]=base
        return result
    calibration=dict(base=vars(base_cal),description={c:vars(v) for c,v in desc_cal.items()},global_score=vars(global_cal),training_images=tr)
    return tr,va,te,pool,score_map,calibration


def main():
 p=ensure_dirs();OUT.mkdir(parents=True,exist_ok=True);data=load_bundle(with_candidates=True)
 props=uniform_proposals(pd.read_csv(p['out_proposals']/'proposals_selected.csv'))
 W,E,D,G,generic,margin=load_inputs(p,data)
 folds=[];per=[];selected=[];calibrations={};grid=load_config('fusion')['fusion']['lambda_grid']
 for fold in sorted(data.inner):
  tr,inner,test,pool,score_map,calibration=build_fold(data,props,fold,D,G,generic,margin);calibrations[str(fold)]=calibration
  for setting in ['A','B']:
   for method in METHODS:
    if setting=='B' and method in ['H2','H3','H4']:continue
    def val(lam):return evaluate(inner,data.candidates,score_map(inner,method,lam,setting),data.gt,pool=pool if setting=='A' else None)
    lam,threshold,objective=choose_lambda(grid if method in ['H5','H6','H7','H8','H9','H10','H11'] else [0],val)
    prediction=evaluate(test,data.candidates,score_map(test,method,lam,setting),data.gt,threshold,pool if setting=='A' else None)
    folds.append(dict(setting=setting,method=method,fold=fold,seed=int(os.environ.get('HVRG_SEED','0')),lambda_value=lam,threshold=threshold,**summarize(prediction)))
    per.extend(prediction.assign(setting=setting,method=method,fold=fold,seed=int(os.environ.get('HVRG_SEED','0'))).to_dict('records'))
    selected.append(dict(setting=setting,method=method,fold=fold,lambda_value=lam,threshold=threshold,validation_recall=objective[0],validation_mean_iou=objective[1],validation_images=inner))
 F=pd.DataFrame(folds);PI=pd.DataFrame(per)
 save_csv(OUT/'reranking_folds.csv',F);save_csv(OUT/'reranking_per_image.csv',PI);save_json(OUT/'selected_parameters.json',selected);save_json(OUT/'calibration.json',calibrations)
 metrics=['recall@5_iou0.5','recall@1_iou0.5','recall@5_iou0.75','mean_best_iou@5','fpr']
 S=F.groupby(['setting','method'])[metrics].agg(['mean','std']);S.columns=[f'{a}_{b}' for a,b in S.columns];S=S.reset_index();save_csv(OUT/'reranking_summary.csv',S)
 micro=[]
 for (setting,method),g in PI.groupby(['setting','method']):micro.append(dict(setting=setting,method=method,**summarize(g)))
 save_csv(OUT/'reranking_micro.csv',micro)
 pairs=[];events=dict(zip(data.man.image_id,data.man.date_group.astype(str)))
 for a,b,setting in [('H7','H0','B'),('H7','H6','B'),('H7','H8','B'),('H7','H9','B'),('H7','H10','B'),('H4','H3','A')]:
  x=PI[(PI.setting==setting)&(PI.method==a)&(PI.is_positive==1)].set_index('image_id')
  y=PI[(PI.setting==setting)&(PI.method==b)&(PI.is_positive==1)].set_index('image_id')
  both=x[['best_iou']].join(y[['best_iou']],lsuffix='_a',rsuffix='_b',validate='one_to_one');delta=both.best_iou_a-both.best_iou_b
  pairs.append(dict(a=a,b=b,setting=setting,**cluster_bootstrap(delta.to_numpy(),np.array([events[k] for k in both.index]))))
 save_csv(OUT/'reranking_paired.csv',pairs)
 # Gate admission uses ONLY inner validation, never the test summary.
 chosen=pd.DataFrame(selected);by=lambda m:chosen[(chosen.setting=='B')&(chosen.method==m)].set_index('fold').validation_recall
 gain=by('H7')-by('H0');controls=by('H7')-pd.concat([by('H8'),by('H10')],axis=1).max(axis=1)
 passed=bool(gain.mean()>0 and controls.mean()>0)
 save_json(OUT/'gate_admission.json',dict(protocol=PROTOCOL,passed=passed,scope='inner_validation_only',mean_validation_gain=float(gain.mean()),mean_control_gain=float(controls.mean()),reason='Gate 2: positive validation gain over D8 and shuffled/generic controls is required'))
 (p['out_reports']/'frozen_reranking_results.md').write_text('# 修正协议冻结重排序\n\n折均值与图像微平均分别保存；每折仅内层验证选择lambda及拒检阈值。H9是真正错误全局描述条件下的重新生成。H8打乱H描述，与H7保持相同上下文条件。\n\n'+S.to_string(index=False)+'\n\n门控准入（仅内层验证）：'+str(passed)+'\n\n未独立复核生成形态；不得把相似度和语法有效当作真实性。',encoding='utf-8')
 print('RERANK_V2_OK')
if __name__=='__main__':main()
