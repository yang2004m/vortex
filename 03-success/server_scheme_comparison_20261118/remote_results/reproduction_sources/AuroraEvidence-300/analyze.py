import json,sys,hashlib,platform,re,collections,csv
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image,ImageDraw
from scipy.stats import spearmanr
from run import ROOT,items,dump,norm,iou,SEED
from train import Model,load_data,batch

SKILL=Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling')
sys.path.insert(0,str(SKILL/'tools/figure/scripts'))
from export_figure import export_figure
from visual_qa import audit_layout
sys.path.insert(0,str(ROOT/'utils'))
import plot_style
plot_style.apply_publication_style(language='en',width='report')
plt.rcParams['figure.constrained_layout.use']=False

COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#E69F00']
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','font.family':'DejaVu Sans'})
CONTRACTS=[]
def save(fig,name,claim,xlabel='',ylabel=''):
    fig.set_size_inches(7,4.4);fig.tight_layout(pad=1.5)
    issues=audit_layout(fig)
    assert not any(level=='FAIL' for level,msg in issues),(name,issues)
    export_figure(fig,str(ROOT/'figures'/name),formats=['svg','png'],dpi=300,size_inches=(7,4.4),grayscale_preview=False,tight=False)
    (ROOT/'figures/_qa').mkdir(exist_ok=True)
    with Image.open(ROOT/'figures'/(name+'.png')) as im:im.convert('L').save(ROOT/'figures/_qa'/(name+'_grayscale.png'),dpi=(300,300))
    CONTRACTS.append(dict(file=name,claim=claim,unit='cosine / IoU / loss / proportion as labeled',sample_unit='region for retrieval; image average for localization; day for paired CI',size_inches=[7,4.4],dpi=300,x=xlabel,y=ylabel,layout_issues=issues))
    plt.close(fig)

def retrieval(sim,ids,days,name,split):
    rows=[]
    for i in range(len(sim)):
        order=np.argsort(-sim[i]);rank=int(np.flatnonzero(order==i)[0])+1
        wrong=np.delete(sim[i],i);same=[j for j in range(len(ids)) if j!=i and ids[j]==ids[i]]
        cross=[j for j in range(len(ids)) if days[j]!=days[i]]
        rows.append(dict(modality=name,split=split,index=i,image=ids[i],exact_rank=rank,exact_r1=int(rank==1),exact_r5=int(rank<=5),same_source_image_r1=int(ids[order[0]]==ids[i]),same_source_image_r5=int(any(ids[j]==ids[i] for j in order[:5])),paired_cosine=float(sim[i,i]),hardest_wrong_cosine=float(wrong.max()) if len(wrong) else None,paired_margin=float(sim[i,i]-wrong.max()) if len(wrong) else None,same_image_wrong_max=float(sim[i,same].max()) if same else None,cross_day_wrong_max=float(sim[i,cross].max()) if cross else None))
    return rows

def effective_rank(x):
    s=np.linalg.svd(x-x.mean(0),compute_uv=False);p=s/s.sum().clip(1e-8);return float(np.exp(-(p*np.log(p.clip(1e-12))).sum()))

def run(frozen_only=False):
    xs=items();vectors=collections.defaultdict(list);records=[];image_rows=[];candidate_rows=[]
    historical={}
    for row in csv.DictReader(open('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign/data/manifests/sample_manifest.csv',encoding='utf-8-sig')):
        if str(row.get('label'))=='1' and Path(row['image_path']).exists():
            historical[hashlib.sha256(Path(row['image_path']).read_bytes()).hexdigest()]=row['image_id']
    overlap={split:[dict(image=x['id'],historical_positive_id=historical[x['image_sha256']]) for x in xs if x['split']==split and x['image_sha256'] in historical] for split in ['train','val','test']}
    dump(ROOT/'results/historical_annotation_overlap.json',overlap)
    for x in xs:
        z=np.load(ROOT/'cache'/(x['id'].replace('/','__')+'.npz'))
        image_rows.append(dict(image=x['id'],split=x['split'],day=x['day'],group=x['group'],regions=len(x['regions']),candidates=len(z['candidates'])))
        for i,r in enumerate(x['regions']):
            idx=len(records);records.append(dict(index=idx,image=x['id'],region=r['region_id'],split=x['split'],day=x['day'],box_area=float((z['boxes'][i,2:]-z['boxes'][i,:2]).prod()),description_words=len(r['description'].split()),explanation_words=len(r['explanation'].split()),removed_sentences=len(r['removed_verdict_sentences'])))
            for k in ['crop_visual','description','explanation','explanation_raw']:vectors[k].append(z[k][i])
            vectors['global_visual'].append(z['global_visual'][0])
            overlap=iou(z['candidates'],z['boxes'][i]);dscore=z['visual']@z['description'][i];escore=z['visual']@z['explanation'][i]
            for j,(ov,ds,es) in enumerate(zip(overlap,dscore,escore)):
                candidate_rows.append(dict(index=idx,image=x['id'],region=r['region_id'],split=x['split'],candidate=j,iou=float(ov),description_cosine=float(ds),explanation_cosine=float(es)))
    vectors={k:norm(np.stack(v)) for k,v in vectors.items()};meta=pd.DataFrame(records);meta.to_csv(ROOT/'data/region_manifest.csv',index=False,encoding='utf-8-sig');pd.DataFrame(image_rows).to_csv(ROOT/'data/image_manifest.csv',index=False,encoding='utf-8-sig')
    cand=pd.DataFrame(candidate_rows);cand.to_csv(ROOT/'results/candidate_similarity_iou.csv.gz',index=False,compression='gzip')
    np.savez_compressed(ROOT/'results/frozen_vectors.npz',**vectors)
    similarities={};retr=[];spectra={};neighbors=[]
    for a,b in [('crop_visual','description'),('crop_visual','explanation'),('crop_visual','explanation_raw'),('global_visual','description'),('global_visual','explanation'),('description','explanation'),('description','explanation_raw'),('crop_visual','global_visual'),('explanation','explanation_raw'),('crop_visual','crop_visual'),('description','description'),('explanation','explanation')]:
        name=a+'__'+b;s=vectors[a]@vectors[b].T;similarities[name]=s
        pair_ids=np.asarray((meta['image']+'#'+meta['region']).tolist(),dtype=str)
        np.savez_compressed(ROOT/'results'/(name+'_matrix.npz'),similarity=s,row_ids=pair_ids,column_ids=pair_ids)
        pd.DataFrame(s,index=meta['image']+'#'+meta['region'],columns=meta['image']+'#'+meta['region']).to_csv(ROOT/'results'/(name+'_matrix.csv.gz'),compression='gzip')
        if a!=b:
            for i in range(len(s)):
                for rank,j in enumerate(np.argsort(-s[i])[:5],1):
                    neighbors.append(dict(modality=name,source=meta.iloc[i]['image']+'#'+meta.iloc[i]['region'],target=meta.iloc[j]['image']+'#'+meta.iloc[j]['region'],source_split=meta.iloc[i]['split'],target_split=meta.iloc[j]['split'],rank=rank,cosine=float(s[i,j]),recorded_pair=bool(i==j),scope='all-split diagnostic only; not a training or test-retrieval bank'))
            for split in ['train','val','test','all']:
                sel=np.arange(len(meta)) if split=='all' else np.flatnonzero(meta.split.to_numpy()==split)
                retr+=retrieval(s[np.ix_(sel,sel)],meta.image.to_numpy()[sel],meta.day.to_numpy()[sel],name,split)
    ret=pd.DataFrame(retr);ret.to_csv(ROOT/'results/retrieval_per_region.csv',index=False,encoding='utf-8-sig')
    ret.groupby(['modality','split'])[['exact_r1','exact_r5','same_source_image_r1','same_source_image_r5','paired_cosine','paired_margin']].mean().to_csv(ROOT/'results/retrieval_summary.csv')
    pd.DataFrame(neighbors).to_csv(ROOT/'results/top5_crossmodal_neighbors.csv',index=False,encoding='utf-8-sig')
    # Train-fitted centering diagnostic; no validation/test vectors fit means.
    tr=meta.split.to_numpy()=='train';c=norm(vectors['crop_visual']-vectors['crop_visual'][tr].mean(0));d=norm(vectors['description']-vectors['description'][tr].mean(0));center=c@d.T
    np.savez_compressed(ROOT/'results/train_centered_crop_description.npz',similarity=center)
    centered=[]
    for split in ['train','val','test']:
        sel=np.flatnonzero(meta.split.to_numpy()==split);centered+=retrieval(center[np.ix_(sel,sel)],meta.image.to_numpy()[sel],meta.day.to_numpy()[sel],'train_centered_crop_description',split)
    pd.DataFrame(centered).to_csv(ROOT/'results/centered_retrieval.csv',index=False)
    for k,v in vectors.items():spectra[k]=dict(effective_rank_centered=effective_rank(v),mean_offdiagonal_cosine=float((v@v.T)[~np.eye(len(v),dtype=bool)].mean()),mean_norm=float(np.linalg.norm(v,axis=1).mean()))
    dump(ROOT/'results/representation_spectra.json',spectra)
    # Within-image score/IoU correlations. These are annotation agreement, not class accuracy.
    corr=[]
    for idx,g in cand.groupby('index'):
        for text in ['description','explanation']:
            rho=float(spearmanr(g['iou'],g[text+'_cosine']).statistic)
            corr.append(dict(index=int(idx),split=g.iloc[0]['split'],text=text,spearman_iou=rho))
    pd.DataFrame(corr).to_csv(ROOT/'results/score_iou_correlations.csv',index=False)
    # Finite-value/shape/EDA contract before figures.
    dump(ROOT/'results/data_profile.json',dict(regions=len(meta),images=len(xs),missing_metadata=meta.isna().sum().to_dict(),numeric=meta.select_dtypes('number').describe().to_dict(),similarity_shapes={k:list(v.shape) for k,v in similarities.items()},all_finite=all(np.isfinite(v).all() for v in vectors.values()),questions={'q1':'multimodal similarity and exact-pair retrieval','q2':'adapter training/ablation','q3':'held-out text-conditioned localization'}))

    # q1 figures: distribution, relationship, retrieval and heatmaps.
    fig,ax=plt.subplots();s=similarities['crop_visual__description'];wrong=s[~np.eye(len(s),dtype=bool)]
    ax.hist(wrong,bins=35,density=True,alpha=.55,color=COLORS[0],label='Other-pair (may also be valid)');ax.hist(np.diag(s),bins=20,density=True,alpha=.6,color=COLORS[1],label='Recorded pair');ax.set(xlabel='Frozen crop-description cosine',ylabel='Density');ax.legend(fontsize=8);save(fig,'raw_q1_cosine_distribution','Recorded versus other pairs; other pairs are not expert negatives')
    fig,ax=plt.subplots();ax.scatter(meta.description_words,np.diag(s),s=14,alpha=.6,color=COLORS[0]);ax.set(xlabel='Description word count',ylabel='Paired cosine');save(fig,'raw_q1_length_similarity','Check whether text length associates with similarity')
    fig,ax=plt.subplots();sel=np.flatnonzero(meta.split.to_numpy()=='test');im=ax.imshow(s[np.ix_(sel,sel)],cmap='cividis',aspect='auto');fig.colorbar(im,ax=ax,label='Cosine');ax.set(xlabel='Test descriptions',ylabel='Test crops');ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True));ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True));save(fig,'raw_q1_test_heatmap','Test cross-modal exact pairing matrix')
    fig,ax=plt.subplots();rr=ret[(ret.modality=='crop_visual__description')&(ret.split=='test')];ax.hist(rr.exact_rank,bins=min(15,len(rr)),color=COLORS[0]);ax.set(xlabel='Exact recorded text rank',ylabel='Test region count');save(fig,'process_q1_retrieval_ranks','Ranking is exact recorded pairing, not exclusive semantic correctness')
    fig,ax=plt.subplots();groups=['crop_visual__description','crop_visual__explanation','crop_visual__explanation_raw','global_visual__description'];vals=[ret[(ret.modality==k)&(ret.split=='test')].exact_r1.mean() for k in groups];ax.barh(['Crop / description','Crop / clean reason','Crop / raw reason','Full image / description'],vals,color=COLORS[:4]);ax.set(xlim=(0,1),xlabel='Test exact-pair Recall@1');save(fig,'result_q1_retrieval','Compare text/image modalities without claiming truth labels')

    if frozen_only:
        dump(ROOT/'results/frozen_figure_contracts.json',CONTRACTS)
        print(ret.groupby(['modality','split'])[['exact_r1','exact_r5','paired_cosine','paired_margin']].mean().to_string(),flush=True)
        return

    summaries=json.loads((ROOT/'results/training_summary.json').read_text());summary=pd.DataFrame(summaries);summary.to_csv(ROOT/'results/training_summary.csv',index=False)
    histories=[]
    for f in (ROOT/'results').glob('*_seed*.json'):
        if f.stem.endswith('_predictions'):continue
        o=json.loads(f.read_text())
        if 'history' not in o:continue
        for h in o['history']:histories.append(dict(variant=f.stem.rsplit('_seed',1)[0],seed=int(f.stem.rsplit('_seed',1)[1]),**h))
    hist=pd.DataFrame(histories);hist.to_csv(ROOT/'results/training_history.csv',index=False)
    fig,ax=plt.subplots();ax.hist(meta.box_area,bins=20,color=COLORS[0]);ax.set(xlabel='Proposal box area / full image area',ylabel='Region count');save(fig,'raw_q2_box_area','Assess noisy supervision size distribution')
    fig,ax=plt.subplots();ax.scatter(meta.description_words,meta.explanation_words,s=15,color=COLORS[0],alpha=.65);ax.set(xlabel='Description words',ylabel='Clean explanation words');save(fig,'raw_q2_text_lengths','Description and explanation supervision budgets')
    fig,ax=plt.subplots();counts=pd.DataFrame(image_rows).groupby(['split','group']).size().unstack(fill_value=0);counts.plot.bar(ax=ax,color=COLORS[:2]);ax.set(ylabel='Images',xlabel='Split');ax.tick_params(axis='x',rotation=0);save(fig,'raw_q2_split_counts','Training composition and held-out set counts')
    fig,ax=plt.subplots();
    for k,col,ls in zip(['full','no_explanation','shuffled','visual_only'],COLORS,['-','--','-.',':']):
        h=hist[(hist.variant==k)&(hist.seed==0)];ax.plot(h.epoch,h.loss,label=k,color=col,linestyle=ls)
    ax.set(xlabel='Epoch',ylabel='Training objective');ax.legend(fontsize=8);save(fig,'process_q2_losses','Optimization curves; losses across different objectives are not performance comparisons')
    fig,ax=plt.subplots();
    for k,col,ls in zip(['full','shuffled','visual_only'],COLORS,['-','--','-.']):
        h=hist[(hist.variant==k)&(hist.seed==0)].dropna(subset=['val_best5_iou']);ax.plot(h.epoch,h.val_best5_iou,label=k,color=col,linestyle=ls)
    ax.set(xlabel='Epoch',ylabel='Validation mean best IoU@5');ax.legend(fontsize=8);save(fig,'process_q2_validation','Validation-only checkpoint selection')
    fig,ax=plt.subplots();t=summary[summary.split=='test'];means=t.groupby('variant').best5_iou.mean().sort_values();ax.barh(means.index,means.values,color=COLORS[0]);ax.set(xlabel='Test mean best IoU@5 (JSON proposals)',xlim=(0,1));ax.tick_params(axis='y',labelsize=8);save(fig,'result_q2_ablation','Test localization agreement across variants; seeds not independent samples')

    frozen=json.loads((ROOT/'results/frozen_seed0_test_predictions.json').read_text());full=json.loads((ROOT/'results/full_seed0_test_predictions.json').read_text())
    base=pd.DataFrame(frozen);new=pd.DataFrame(full)
    fig,ax=plt.subplots();ax.hist(base.oracle_iou,bins=15,color=COLORS[0]);ax.set(xlabel='Best original candidate IoU',ylabel='Test regions');save(fig,'raw_q3_candidate_oracle','Candidate coverage ceiling before learned refinement')
    fig,ax=plt.subplots();ax.scatter(base.best5_iou,new.best5_iou,color=COLORS[0],s=22);ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='Frozen best IoU@5',ylabel='Full model best IoU@5',xlim=(0,1),ylim=(0,1));save(fig,'process_q3_refinement','Paired regional agreement changes')
    delta=new.best5_iou.to_numpy()-base.best5_iou.to_numpy();fig,ax=plt.subplots();ax.hist(delta,bins=15,color=COLORS[0]);ax.axvline(0,color='gray',ls='--');ax.set(xlabel='Full minus frozen best IoU@5',ylabel='Test region count');save(fig,'result_q3_paired_changes','Distribution includes both improvements and regressions')
    # Day-cluster paired bootstrap for preregistered comparisons, fixed seed0.
    contrasts=[];rng=np.random.default_rng(SEED)
    for name in ['frozen','shuffled','visual_only','no_explanation','no_localizer','box_only','full_stepmatched']:
        a=pd.DataFrame(full);b=pd.DataFrame(json.loads((ROOT/f'results/{name}_seed0_test_predictions.json').read_text()));m=a.merge(b,on=['image','region','day'],suffixes=('_full','_control'))
        m['delta']=m.best5_iou_full-m.best5_iou_control;group=m.groupby('day').delta.mean().to_numpy();boot=np.mean(rng.choice(group,(2000,len(group)),replace=True),axis=1)
        contrasts.append(dict(comparison='full - '+name,seed=0,n_days=len(group),mean_day_delta=float(group.mean()),ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),ci='exploratory day cluster bootstrap, no multiplicity correction'))
    pd.DataFrame(contrasts).to_csv(ROOT/'results/paired_contrasts.csv',index=False)

    # Adapted oracle-crop similarity is a separate diagnostic, never detector input.
    ds=load_data();ck=torch.load(ROOT/'checkpoints/full_seed0.pt',map_location='cpu',weights_only=False);model=Model(ck['dim'],'full');model.load_state_dict(ck['state']);model.eval();hs=[];zs=[]
    with torch.no_grad():
        for x in ds:
            b=batch([x],'cpu');b['v']=b['c'][:,None,:];b['p']=b['box'][:,None,:];_,_,h,z=model(b['v'],b['g'],b['p'],b['d'],b['e']);hs.append(h[0,0].numpy());zs.append(z[0].numpy())
    adapted=np.stack(hs)@np.stack(zs).T;np.savez_compressed(ROOT/'results/adapted_oracle_crop_text_similarity.npz',similarity=adapted)
    ar=[]
    for split in ['train','val','test']:
        sel=np.flatnonzero(meta.split.to_numpy()==split);ar+=retrieval(adapted[np.ix_(sel,sel)],meta.image.to_numpy()[sel],meta.day.to_numpy()[sel],'full_adapted_oracle_crop_fused_text',split)
    pd.DataFrame(ar).to_csv(ROOT/'results/adapted_oracle_crop_retrieval.csv',index=False)

    # Fixed target queries: diagnostic outputs only, no class/AP metric.
    queries=np.load(ROOT/'cache/query_embeddings.npy');fixed=[]
    with torch.no_grad():
        for x in xs:
            if x['split']!='test':continue
            z=np.load(ROOT/'cache'/(x['id'].replace('/','__')+'.npz'))
            for q in range(len(queries)):
                b={k:torch.tensor(v[None],dtype=torch.float32) for k,v in dict(v=z['visual'],g=z['global_visual'][0],p=z['candidates'],d=queries[q],e=queries[q]).items()}
                s,bb,_,_=model(b['v'],b['g'],b['p'],b['d'],b['e']);order=torch.argsort(s[0],descending=True)[:5]
                fixed.append(dict(image=x['id'],query=q,scores=s[0,order].tolist(),boxes=bb[0,order].tolist()))
    dump(ROOT/'results/fixed_query_diagnostic_predictions.json',fixed)
    # Image examples from saved query-conditioned predictions.
    lookup={x['id']:x for x in xs};gallery=[]
    for n,row in enumerate(full[:12]):
        x=lookup[row['image']];im=Image.open(x['image']).convert('RGB');w,h=im.size;dr=ImageDraw.Draw(im)
        gt=next(r['box'] for r in x['regions'] if r['region_id']==row['region']);pred=row['top_box']
        for box,color in [(gt,'cyan'),(pred,'red')]:dr.rectangle([box[0]*w,box[1]*h,box[2]*w-1,box[3]*h-1],outline=color,width=2)
        target=ROOT/'results'/f'example_{n:02d}.png';im.save(target);gallery.append(f'<p>{row["image"]} {row["region"]}: cyan=JSON proposal, red=prediction; text-conditioned, not blind vortex detection.</p><img src="{target.name}" width="440">')
    (ROOT/'results/examples.html').write_text('<meta charset="utf-8"><h1>Text-conditioned held-out examples</h1>'+''.join(gallery),encoding='utf-8')
    # True model flow; distinct from data plots.
    fig,ax=plt.subplots();ax.axis('off');labels=['Read-only images + JSON boxes/text','300 train / 20 val / 20 test (day-isolated)','Frozen Qwen: candidates, full images, crops, texts','Spatial + text adapters; score + localization heads','Validation checkpoint; ablations; test proposal agreement']
    for i,label in enumerate(labels):
        y=.9-i*.19;ax.text(.5,y,label,ha='center',va='center',bbox=dict(boxstyle='round,pad=.5',facecolor='#e8f2f8',edgecolor=COLORS[0]),fontsize=9,transform=ax.transAxes)
        if i<4:ax.annotate('',xy=(.5,y-.14),xytext=(.5,y-.045),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='gray'))
    save(fig,'flow_overall_model','Actual implemented pipeline; crop is training supervision, not inference input')
    flows={
        'q1':['Frozen image/text embeddings','Pairwise cosine and train-only centering','Exact recorded pairing; cross-day alternatives','Similarity matrices, retrieval and spectra'],
        'q2':['Train boxes, crops, description and clean reason','Spatial/text adapters; score and box heads','40 epochs OR 640-update control; val checkpoints','Full, ablations, shuffled and geometry controls'],
        'q3':['Held-out full images; fixed candidate grid','Given region text OR fixed target queries','Scoring, box refinement and NMS','Proposal agreement OR unscored diagnostic boxes']}
    for question,labels in flows.items():
        fig,ax=plt.subplots();ax.axis('off')
        for i,label in enumerate(labels):
            y=.87-i*.23;ax.text(.5,y,label,ha='center',va='center',bbox=dict(boxstyle='square,pad=.5',facecolor='#eef2f4',edgecolor='gray'),fontsize=9,transform=ax.transAxes)
            if i<3:ax.annotate('',xy=(.5,y-.17),xytext=(.5,y-.05),xycoords='axes fraction',arrowprops=dict(arrowstyle='->',color='gray'))
        save(fig,'flow_'+question+'_model','Implemented '+question+' dependency chain')
    dump(ROOT/'results/figure_contracts.json',CONTRACTS)
    # Honest technical summary from executed tables.
    result=t.groupby('variant')[['best5_iou','recall5_05','top1_iou']].mean().sort_values('best5_iou',ascending=False)
    text='# 实验结果（探索性）\n\n训练300张：002=270、001=30，保留原100张；验证/测试与100图轮次完全相同。验证20、测试20，按自然日及精确图像哈希隔离。所有类别字段未用于训练。\n\n'
    text+='## 定位一致性\n\n评价真值是未审核JSON建议框，查询是该区域文本，不能解释为专家确认的涡旋检测性能。表为两个训练种子均值；frozen为确定性单次。\n\n'+result.to_markdown()+'\n\n'
    text+='## 配对差值\n\nseed0，按日期簇重采样；仅探索性，不做多重比较后的显著性主张。\n\n'+pd.DataFrame(contrasts).to_markdown(index=False)+'\n\n'
    fullmean=float(result.loc['full','best5_iou']);frozenmean=float(result.loc['frozen','best5_iou'])
    text+=f'完整模型两种子Mean Best IoU@5={fullmean:.4f}，冻结基线={frozenmean:.4f}。这是JSON建议框一致性的变化，不是独立涡旋检测增益。\n\n'
    text+=f'完整模型减打乱文本均值={fullmean-float(result.loc["shuffled","best5_iou"]):+.4f}；减仅视觉={fullmean-float(result.loc["visual_only","best5_iou"]):+.4f}；减去解释={fullmean-float(result.loc["no_explanation","best5_iou"]):+.4f}。需结合上表区间，不因超过冻结基线就归因于语言。\n\n'
    text+='## 相似度\n\n所有矩阵均保存行列索引。exact-pair检索只判断原记录配对，不证明其他文本错误。去类别结论解释与原解释分别编码；训练均值中心化只用训练集拟合。adapted_oracle_crop是已知框裁剪诊断，不是检测输入。\n\n'
    text+='## 限制\n\nJSON框及文本未人工确认；文本清洗采用保守句段过滤，原文及删除句已保存。自然日是事件代理，不保证真实事件独立；缺少完整涡旋实例真值，不计算AP、分类准确率或FPR。固定目标查询仅输出候选供审核。候选池及像素预算与旧项目不同，不能直接拼接旧指标。跨日期错配仍可能语义有效；打乱对照保存映射但无专家错配真值。\n'
    (ROOT/'results/实验报告.md').write_text(text,encoding='utf-8')
    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}
    external={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_qwen_embedding_study/src/load_qwen_embedding.py'),Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_qwen_embedding_study/src/qwen3_vl_embedding_official.py'),Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/Qwen3-VL-Embedding-2B/config.json')]}
    dump(ROOT/'results/复现清单.json',dict(seed=SEED,python=sys.version,platform=platform.platform(),torch=torch.__version__,numpy=np.__version__,command='/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/.venv/Scripts/python.exe run.py --stage all',source_sha256=sources,external_readonly_sha256=external,manifest_sha256=hashlib.sha256((ROOT/'data/manifest.json').read_bytes()).hexdigest(),inputs='Image and annotation SHA256 stored per image in data/manifest.json',limitations='Teacher proposal agreement only; no class supervision; full model weight hash/upstream revision not independently certified'))
    print(result.to_string(),flush=True)

if __name__=='__main__':run('--frozen-only' in sys.argv)
