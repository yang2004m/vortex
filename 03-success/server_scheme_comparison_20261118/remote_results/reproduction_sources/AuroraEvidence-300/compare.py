"""Paired comparison to the frozen 100-image experiment; exploratory reuse of test."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from run import ROOT,SEED,dump

def run():
    from analyze import save,CONTRACTS
    oldroot=Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraEvidence-100')
    oldmanifest=json.loads((oldroot/'data/manifest.json').read_text(encoding='utf-8'))
    newmanifest=json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8'))
    for split in ['val','test']:assert oldmanifest[split]==newmanifest[split]
    oldmeta=pd.read_csv(oldroot/'data/region_manifest.csv');newmeta=pd.read_csv(ROOT/'data/region_manifest.csv')
    oi=np.flatnonzero(oldmeta.split.to_numpy()=='test');ni=np.flatnonzero(newmeta.split.to_numpy()=='test')
    raw_old=np.load(oldroot/'results/crop_visual__description_matrix.npz')['similarity'][np.ix_(oi,oi)]
    raw_new=np.load(ROOT/'results/crop_visual__description_matrix.npz')['similarity'][np.ix_(ni,ni)]
    max_error=float(np.max(np.abs(raw_old-raw_new)));assert max_error<1e-6,'Frozen held-out embeddings should be unchanged'
    dump(ROOT/'results/fixed_test_similarity_check.json',dict(max_cosine_difference=max_error,test_regions=len(ni),same_validation_test_records=True))
    old=pd.DataFrame(json.loads((oldroot/'results/training_summary.json').read_text()))
    new=pd.DataFrame(json.loads((ROOT/'results/training_summary.json').read_text()))
    rows=[]
    for variant in sorted(set(old.variant)&set(new.variant)):
        for seed in [0,1]:
            a=old[(old.variant==variant)&(old.seed==seed)&(old.split=='test')]
            b=new[(new.variant==variant)&(new.seed==seed)&(new.split=='test')]
            if a.empty or b.empty:continue
            x=dict(variant=variant,seed=seed)
            for metric in ['best5_iou','top1_iou','recall5_05','recall1_05','recall5_03']:
                x[metric+'_100']=float(a.iloc[0][metric]);x[metric+'_300']=float(b.iloc[0][metric]);x[metric+'_delta']=float(b.iloc[0][metric]-a.iloc[0][metric])
            rows.append(x)
    tab=pd.DataFrame(rows);tab.to_csv(ROOT/'results/data_scale_comparison.csv',index=False)
    contrasts=[];rng=np.random.default_rng(SEED)
    for variant in ['full','full_stepmatched','no_explanation','shuffled','visual_only']:
        oldvariant='full' if variant=='full_stepmatched' else variant
        for seed in [0,1]:
            a=pd.DataFrame(json.loads((oldroot/f'results/{oldvariant}_seed{seed}_test_predictions.json').read_text()))
            b=pd.DataFrame(json.loads((ROOT/f'results/{variant}_seed{seed}_test_predictions.json').read_text()))
            m=a.merge(b,on=['image','region','day'],suffixes=('_100','_300'),validate='one_to_one');assert len(m)==len(a)==len(b)
            m['delta']=m.best5_iou_300-m.best5_iou_100;g=m.groupby('day').delta.mean().to_numpy();boot=rng.choice(g,(2000,len(g)),replace=True).mean(1)
            contrasts.append(dict(variant_300=variant,variant_100=oldvariant,seed=seed,n_days=len(g),mean_day_delta=float(g.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),scope='exploratory reused test; day-cluster CI; no multiplicity correction'))
    ci=pd.DataFrame(contrasts);ci.to_csv(ROOT/'results/data_scale_paired_ci.csv',index=False)
    metrics=['best5_iou','recall5_05','top1_iou'];fullrows=[]
    for name,df,v in [('100 / 40 epochs',old,'full'),('300 / 40 epochs',new,'full'),('300 / 640 updates',new,'full_stepmatched')]:
        z=df[(df.variant==v)&(df.split=='test')];fullrows.append(dict(setting=name,**{k:float(z[k].mean()) for k in metrics}))
    fulltable=pd.DataFrame(fullrows);fulltable.to_csv(ROOT/'results/full_data_scale_summary.csv',index=False)
    fig,ax=plt.subplots()
    for j,(df,v) in enumerate([(old,'full'),(new,'full'),(new,'full_stepmatched')]):
        z=df[(df.variant==v)&(df.split=='test')].sort_values('seed');ax.scatter([j-.05,j+.05],z.best5_iou,s=35,label=None,color=['#0072B2','#D55E00','#009E73'][j]);ax.plot([j-.17,j+.17],[z.best5_iou.mean()]*2,color='black',lw=1.4)
    ax.set_xticks(range(3),['100 images\n40 epochs','300 images\n40 epochs','300 images\n640 updates']);ax.set(ylabel='Test mean best IoU@5 (JSON agreement)',ylim=(0,1));save(fig,'result_q2_data_scale','Two seed points and mean; repeated exploratory test, not independent events')
    fig,ax=plt.subplots();main=ci[ci.variant_300=='full'];ax.errorbar(main.mean_day_delta,[0,1],xerr=[main.mean_day_delta-main.ci_low,main.ci_high-main.mean_day_delta],fmt='o',color='#0072B2',capsize=3);ax.axvline(0,color='gray',ls='--');ax.set_yticks([0,1],['seed 0','seed 1']);ax.set(xlabel='300 minus 100 best IoU@5, day-cluster 95% CI');save(fig,'result_q3_data_scale_ci','Paired day bootstrap, exploratory, no multiple-comparison correction')
    dump(ROOT/'results/scale_figure_contracts.json',[x for x in CONTRACTS if 'data_scale' in x['file']])
    body='# 100张与300张训练规模对比\n\n'
    body+='300张嵌套保留原100张，002=270、001=30；验证20、测试20与上一轮逐条一致。图像、框、描述、去类别结论解释用于监督，JSON类别未参与训练。\n\n'
    composition=[]
    for count,manifest in [(100,oldmanifest),(300,newmanifest)]:
        rs=[r for x in manifest['train'] for r in x['regions']]
        composition.append(dict(training_images=count,regions=len(rs),days=len({x['day'] for x in manifest['train']}),mean_box_area=float(np.mean([(r['box'][2]-r['box'][0])*(r['box'][3]-r['box'][1]) for r in rs])),mean_description_words=float(np.mean([len(r['description'].split()) for r in rs])),mean_clean_explanation_words=float(np.mean([len(r['explanation'].split()) for r in rs]))))
    pd.DataFrame(composition).to_csv(ROOT/'results/data_scale_composition.csv',index=False)
    body+='## 训练组成\n\n'+pd.DataFrame(composition).to_markdown(index=False)+'\n\n增加了独立日期覆盖，也可能改变框尺度与文本分布，因此不是只改变样本数量的严格因果实验。\n\n'
    body+='## 完整模型\n\n'+fulltable.to_markdown(index=False)+'\n\n'
    body+='40epoch的300图包含更多优化更新，因此同时提供640更新完整模型（与100图40epoch相同更新数）。每行是两种子均值，不把种子当独立样本。\n\n'
    body+='## 逐变体规模差异\n\n'+tab.groupby('variant')[['best5_iou_100','best5_iou_300','best5_iou_delta','recall5_05_100','recall5_05_300']].mean().to_markdown()+'\n\n'
    body+='## 日期配对区间\n\n'+ci.to_markdown(index=False)+'\n\n'
    retrieval=[]
    for name,base in [('100',oldroot),('300',ROOT)]:
        rr=pd.read_csv(base/'results/adapted_oracle_crop_retrieval.csv');rr=rr[rr.split=='test'];retrieval.append(dict(training_images=int(name),exact_r1=float(rr.exact_r1.mean()),exact_r5=float(rr.exact_r5.mean()),paired_cosine=float(rr.paired_cosine.mean()),paired_margin=float(rr.paired_margin.mean())))
    body+='## 已知框裁剪图文检索诊断\n\n这不是无框检测，候选文本库固定为相同22条测试文本；表为full seed0。\n\n'+pd.DataFrame(retrieval).to_markdown(index=False)+'\n\n'
    body+='## 解释边界\n\n测试集已经用于上一轮分析，因此本轮是固定集合上的探索性规模对比，不是新的盲测。指标衡量未审核JSON建议框的一致性，不是独立涡旋检测精度。自然日是事件代理；区间不进行多重比较校正。更多相邻帧不能等同于更多独立事件。\n'
    (ROOT/'results/扩充训练对比报告.md').write_text(body,encoding='utf-8');print(fulltable.to_string(index=False),flush=True)

if __name__=='__main__':run()
