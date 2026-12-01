"""Posthoc CPU analysis of already saved outputs; no model/encoder execution."""
import sys,json,csv,html,hashlib
from pathlib import Path
from datetime import datetime
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw
from scipy.optimize import linear_sum_assignment
from common import ROOT,read,write,sha,utc
from metrics import evaluate,map_boxes,matching,iou

ARMS=['baseline','crop_only','crop_aligned']

def ids_matched(boxes,gt):
    mat=iou([b['xyxy'] for b in boxes],gt)
    if not mat.size:return set()
    valid=mat>=.5;cost=-(valid.astype(float)*(min(mat.shape)+1)+mat*valid)
    a,b=linear_sum_assignment(cost);return {int(j) for i,j in zip(a,b) if valid[i,j]}

def main():
    run=Path(read(ROOT/'latest_run.json')['path']);out=ROOT/'review'/('analysis_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'));out.mkdir(exist_ok=False)
    assert read(run/'supervisor_exit.json')['exit_code']==0
    audit=read(run/'integrity_audit.json');assert audit['status']=='PASS'
    for p,h in audit['outputs'].items():assert sha(run/p)==h,p
    write(out/'analysis_scope.json',{'run':str(run),'utc':utc(),'original_outputs_sha_verified':len(audit['outputs']),
        'new_model_forwards':0,'new_updates':0,'threshold_sweeps':'posthoc diagnostics; never replace predeclared selected thresholds',
        'real_boxes':'possibly incomplete, known-target diagnostics only','independent_shape_parents':'train3 validation1 test1','training_seeds':1})
    raw={};recs={};results={};cached_boxes={};matched={};table=[];histrows=[]
    for a in ARMS:
        raw[a]={k:dict(np.load(run/a/f'{k}_raw.npz')) for k in ['synthetic_test','real_known','real_unboxed']}
        recs[a]={k:read(run/a/f'{k}_predictions.json') for k in ['synthetic_test','real_known','real_unboxed']}
        results[a]={};cached_boxes[a]={};matched[a]={}
        for split in ['synthetic_test','real_known']:
            rs=recs[a][split];maps=raw[a][split]['R'];results[a][split]={};cached_boxes[a][split]={};matched[a][split]={}
            yy,xx=np.mgrid[:14,:14];valid=(xx-6.5)**2+(yy-6.5)**2<6.9**2
            src=raw[a][split];pp=src['P'];ss=src['S'];rr=src['R'];support=(pp>.5)&valid
            stats={'P_mean_in_fov':float(pp[:,valid].mean()),'S_mean_in_fov':float(ss[:,valid].mean()),
                'S_mean_where_P_above05':float(ss[support].mean()),'S_above095_where_P_above05':float((ss[support]>.95).mean()),
                'P_above05_cells':int(support.sum()),'max_abs_R_minus_P_times_S':float(np.abs(rr-pp*ss).max()),
                'R_never_exceeds_P':bool((rr<=pp+1e-6).all())}
            for lab in [0,1]:
                indices=np.array([r['label']==lab for r in rs]);stats[f'S_mean_label{lab}']=float(ss[indices][:,valid].mean())
            results[a][split]['map_stats']=stats
            for t in [.3,.5,.7]:
                bs=[map_boxes(z,t) for z in maps];cached_boxes[a][split][t]=bs
                sets=[ids_matched(b,r['known_boxes']) for b,r in zip(bs,rs)];matched[a][split][t]=sets
                hits=sum(map(len,sets));targets=sum(len(r['known_boxes']) for r in rs)
                metrics={'threshold':t,'known_matches':hits,'known_targets':targets,'known_recall':hits/max(1,targets),'boxes':sum(map(len,bs)),
                    'boxes_on_registered_negative_images':sum(len(b) for b,r in zip(bs,rs) if r['label']==0),
                    'median_predicted_box_area':float(np.median([(z['xyxy'][2]-z['xyxy'][0])*(z['xyxy'][3]-z['xyxy'][1]) for b in bs for z in b]))}
                if split=='synthetic_test':metrics['localization']=evaluate(maps,[{'boxes':r['known_boxes']} for r in rs],t)
                else:metrics['localization_f1']=None
                results[a][split][str(t)]=metrics
        for split in ['synthetic_test','real_known']:
            assert np.array_equal(raw['baseline'][split]['P'],raw[a][split]['P'])
        sm=read(run/a/'summary.json');crop=read(run/a/'crop_test.json');primary=read(run/a/'synthetic_test_metrics.json')
        table.append({'arm':a,'crop_macroF1':crop['classification']['macro_f1'],'crop_errors':int(round((1-crop['classification']['accuracy'])*crop['images'])),
            'selected_epoch':sm['state'].get('selected_epoch',0),'trained_updates':sm['counts']['optimization_updates'],
            'threshold':primary['threshold'],'primary_synthetic_F1':primary['localization']['f1'],
            'fixed05_synthetic_F1':results[a]['synthetic_test']['0.5']['localization']['f1'],
            'primary_known_real_matches':read(run/a/'real_known_metrics.json')['known_matches'],
            'fixed05_known_real_matches':results[a]['real_known']['0.5']['known_matches']})
        if a!='baseline':
            for h in read(run/a/'history.json'):
                v=h['validation'];histrows.append({'arm':a,'epoch':h['epoch'],'updates':h['updates'],'lr':h['learning_rate'],
                    'validation_ce':v['ce'],'validation_errors':int(round((1-v['classification']['accuracy'])*v['images'])),
                    'validation_macroF1':v['classification']['macro_f1']})
    changes={}
    for a in ARMS[1:]:
        changes[a]={}
        for split in ['synthetic_test','real_known']:
            rs=recs[a][split];base=matched['baseline'][split][.5];new=matched[a][split][.5];gained=[];lost=[]
            for r,b,n in zip(rs,base,new):
                gained.extend([f"{r['id']}:{i}" for i in n-b]);lost.extend([f"{r['id']}:{i}" for i in b-n])
            changes[a][split]={'gained_known_targets':gained,'lost_known_targets':lost,
                'mean_abs_S_change':float(np.abs(raw[a][split]['S']-raw['baseline'][split]['S']).mean()),
                'mean_abs_R_change':float(np.abs(raw[a][split]['R']-raw['baseline'][split]['R']).mean())}
    write(out/'results.json',{'summary':table,'shared_threshold_diagnostics':results,'paired_target_changes_fixed05':changes})
    with (out/'epoch_data.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(histrows[0]));w.writeheader();w.writerows(histrows)
    write(out/'figure_contract.json',{'core_claim':'Crop classification converges; selected epoch can differ from minimum validation CE',
        'evidence':'40 epoch observations from two arms, one seed; same validation576 views, one morphology parent',
        'panels':['validation CE, log scale','validation misclassified count'],'style':'Okabe-Ito + line/marker redundancy',
        'backend':'matplotlib','export':'8x3.6in, PNG300dpi + editable SVG + grayscale; no inferential error bars',
        'eda':{'rows':len(histrows),'missing':sum(v is None for h in histrows for v in h.values()),'independent_runs_per_arm':1,
            'epoch_range':[1,20],'validation_images':576,'CE_minmax':[min(h['validation_ce'] for h in histrows),max(h['validation_ce'] for h in histrows)],
            'error_count_minmax':[min(h['validation_errors'] for h in histrows),max(h['validation_errors'] for h in histrows)]}})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sys.path.insert(0,'C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
    from setup_style import setup_style
    setup_style(journal='general',lang='en',use_sciplots=False)
    for gray in [False,True]:
        fig,axs=plt.subplots(1,2,figsize=(8,3.6),constrained_layout=True)
        for a,color,style,mark in [('crop_only','#0072B2','-','o'),('crop_aligned','#D55E00','--','s')]:
            hs=[h for h in histrows if h['arm']==a];x=[h['epoch'] for h in hs];col='black' if gray else color
            axs[0].plot(x,[h['validation_ce'] for h in hs],label=a,color=col,linestyle=style,marker=mark,markersize=3)
            axs[1].plot(x,[h['validation_errors'] for h in hs],label=a,color=col,linestyle=style,marker=mark,markersize=3)
            selected=next(r['selected_epoch'] for r in table if r['arm']==a);h=hs[selected-1]
            axs[0].scatter([selected],[h['validation_ce']],s=95,marker='*',color=col,zorder=5)
        axs[0].set_yscale('log');axs[0].set_ylabel('Validation crop CE (log)');axs[0].set_title('Stars: predeclared selected checkpoints')
        axs[1].set_ylabel('Validation crop errors / 576');axs[1].set_ylim(-.15,3.3);axs[1].set_yticks([0,1,2,3]);axs[1].set_title('Highest macro-F1 has selection priority')
        for ax in axs:ax.set_xlabel('Epoch');ax.set_xticks([1,5,10,15,20]);ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.savefig(out/('curves_gray.png' if gray else 'curves.png'),dpi=300)
        if not gray:fig.savefig(out/'curves.svg')
        plt.close(fig)
    rs=recs['baseline']['real_known'];chosen=[]
    def add(indices,reason):
        for i in indices:
            if i not in [x[0] for x in chosen]:chosen.append((i,reason));break
    add([i for i,r in enumerate(rs) if matched['crop_only']['real_known'][.5][i]-matched['crop_only']['real_known'][.3][i]],'threshold03_loses_known_match')
    add(sorted([i for i,r in enumerate(rs) if r['label']==1],key=lambda i:-float(np.abs(raw['crop_only']['real_known']['R'][i]-raw['baseline']['real_known']['R'][i]).mean())),'largest_positive_R_change')
    add([i for i,r in enumerate(rs) if r['known_boxes'] and not matched['baseline']['real_known'][.5][i] and not matched['crop_only']['real_known'][.5][i]],'still_unmatched_at_shared05')
    add(sorted([i for i,r in enumerate(rs) if r['label']==0],key=lambda i:-(len(cached_boxes['baseline']['real_known'][.5][i])-len(cached_boxes['crop_only']['real_known'][.5][i]))),'registered_negative_output_reduction')
    cases=[];cmap=matplotlib.colormaps['magma']
    for number,(i,why) in enumerate(chosen):
        sheet=Image.new('RGB',(1320,3*365),(248,248,248));draw=ImageDraw.Draw(sheet);rowinfo=[]
        for row,a in enumerate(ARMS):
            original=Image.open(rs[i]['image']).convert('RGB').resize((440,440));d=ImageDraw.Draw(original)
            for b in rs[i]['known_boxes']:d.rectangle(b,outline='#56B4E9',width=3)
            for b in cached_boxes[a]['real_known'][.5][i]:d.rectangle(b['xyxy'],outline='#E69F00',width=3)
            sheet.paste(original.resize((330,330)),(0,row*365));draw.text((5,row*365+333),a+' GT=blue pred05=orange',fill='black')
            for col,key in enumerate(['P','S','R'],1):
                z=raw[a]['real_known'][key][i];im=Image.fromarray(np.uint8(cmap(np.clip(z,0,1))[:,:,:3]*255)).resize((330,330),Image.Resampling.BILINEAR)
                sheet.paste(im,(col*330,row*365));draw.text((col*330+5,row*365+333),key+' fixed scale [0,1]',fill='black')
            rowinfo.append({'arm':a,'pred05':cached_boxes[a]['real_known'][.5][i],'pred03':cached_boxes[a]['real_known'][.3][i],
                'matches05':sorted(matched[a]['real_known'][.5][i]),'matches03':sorted(matched[a]['real_known'][.3][i])})
        path=out/f'case_{number+1:02}.png';sheet.save(path)
        cases.append({'case':number+1,'id':rs[i]['id'],'selection_rule':why,'image':rs[i]['image'],'known_boxes':rs[i]['known_boxes'],'panels':12,
            'sheet':path.name,'sheet_sha256':sha(path),'rows':rowinfo})
    write(out/'cases.json',cases)
    heads=['方法','切块分类宏F1','合成定位F1（预定主口径）','主阈值','合成定位F1（共同0.5诊断）','真实已知命中（主口径）','真实已知命中（共同0.5）']
    lines=''
    for r in table:
        vals=[r['arm'],f"{r['crop_macroF1']:.4f}",f"{r['primary_synthetic_F1']:.4f}",r['threshold'],f"{r['fixed05_synthetic_F1']:.4f}",f"{r['primary_known_real_matches']}/129",f"{r['fixed05_known_real_matches']}/129"]
        lines+='<tr>'+''.join(f'<td>{v}</td>' for v in vals)+'</tr>'
    page='''<!doctype html><meta charset="utf-8"><title>切块训练复核</title><style>body{font:17px system-ui;margin:28px;background:#f4f6f8;color:#152536}table{border-collapse:collapse}td,th{border:1px solid #9ba8b5;padding:10px}img{max-width:100%}figure{margin:25px 0}</style><h1>切块训练复核：少一些合成误框，真实定位未显示新增命中</h1><p>主口径沿用合成验证集选阈值，不能训练后改成测试集最优阈值。共同0.5只是预先列出的对照诊断。真实框可能漏标，不计算真实定位F1。以下图像为已存输出的CPU整理，没有新增前向或优化。案例按明确诊断规则选取，不代表总体比例。</p><table><tr>'''
    page+=''.join(f'<th>{h}</th>' for h in heads)+'</tr>'+lines+'</table><h2>训练过程</h2><p>每组单种子20轮，验证576个视图只来自1个父形态，不能把这些视图当成576种独立结构。星号按原先“宏F1优先、CE破同分”的规则选定。</p><img src="curves.png">'
    for z in cases:page+=f'<figure><figcaption>{z["case"]}：{html.escape(z["id"])}；{z["selection_rule"]}。上/中/下：原权重/仅切块/加区域约束；左至右：原图加框、P、S、R。</figcaption><img src="{z["sheet"]}"></figure>'
    (out/'index.html').write_text(page,encoding='utf-8')
    print('ANALYSIS '+str(out),flush=True);print(json.dumps({'table':table,'paired_changes':changes,'real_shared03':{a:results[a]['real_known']['0.3'] for a in ARMS},'real_map_stats':{a:results[a]['real_known']['map_stats'] for a in ARMS},'cases':[{k:z[k] for k in ['case','id','selection_rule']} for z in cases]},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':main()
