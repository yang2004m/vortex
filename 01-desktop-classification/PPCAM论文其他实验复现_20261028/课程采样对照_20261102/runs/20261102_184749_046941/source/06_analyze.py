"""CPU-only audit and pre-specified descriptive comparison. No new model forwards."""
from pathlib import Path
import argparse,csv,hashlib,html,json,sys
import numpy as np
from experiment import ROOT,OLD,PRIOR,CONFIG,read,write,sha,utc
from vendor.metrics import evaluate,select_threshold,iou_matrix

def stability(history,key):
    values=np.array([r[key] for r in history if r['update'] in CONFIG['primary_stability_window']])
    assert len(values)==6 and np.isfinite(values).all()
    return {'mean':float(values.mean()),'sd_population_descriptive':float(values.std(ddof=0)),
            'mean_absolute_successive_change':float(np.abs(np.diff(values)).mean()),
            'min':float(values.min()),'max':float(values.max()),'n_checkpoints':6,
            'values':values.tolist()}

def main(run):
    import torch
    rows=read(run/'dataset_manifest.json')['rows'];byid={r['id']:r for r in rows}
    summaries={};audit={};long=[]
    for arm in CONFIG['encoders']:
        for policy in CONFIG['policies']:
            label=f'{arm}_{policy}';out=run/label;history=read(out/'history.json');summary=read(out/'summary.json')
            assert [r['update'] for r in history]==list(range(50,901,50))
            journal=[json.loads(x) for x in (out/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
            starts=[r for r in journal if r['event']=='batch_started'];updates=[r for r in journal if r['event']=='update_completed']
            assert [r['attempt'] for r in starts]==list(range(1,901)) and [r['update'] for r in updates]==list(range(1,901))
            assert journal[-1]['event']=='worker_exit' and journal[-1]['exit_code']==0
            exit=read(run/f'{label}_process_exit.json');assert exit['durable_wait'] and exit['exit_code']==0
            plan=read(run/f'plan_{policy}.json');digest=hashlib.sha256()
            for entry in plan:digest.update(json.dumps(entry['row_ids'],separators=(',',':')).encode())
            assert digest.hexdigest()==summary['sample_order_sha256']
            assert summary['counters']=={'train_head_forward_images':14400,'validation_head_forward_images':6912,
                'test_head_forward_images':768,'new_encoder_forward_images':0}
            cp=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
            assert cp['state']['updates']==900 and all(int(s['step'])==900 for s in cp['optimizer']['state'].values())
            assert all(k in cp for k in ['torch_rng','cuda_rng','numpy_rng','python_rng'])
            del cp
            raw_checks=0
            for rec in history:
                u=rec['update'];preds=read(out/'validation_predictions'/f'step_{u:04}.json')
                assert len(preds)==384 and {r['id'] for r in preds}=={r['id'] for r in rows if r['split']=='validation'}
                raw=np.load(out/'raw_validation'/f'step_{u:04}.npz',allow_pickle=False)
                obj=raw['objectness_logits'][:,0];boxes=raw['raw_boxes'];assert obj.shape==(384,14,14) and boxes.shape==(384,4,14,14)
                idx=obj.reshape(384,-1).argmax(1)
                for j,p in enumerate(preds):
                    assert p['ground_truth']==byid[p['id']]['boxes']
                    q=p['predictions'][0];cell=int(idx[j]);y,x=divmod(cell,14);v=boxes[j,:,y,x].astype('float64')
                    center=np.array([x+.5+v[0],y+.5+v[1]])/14;wh=1/(1+np.exp(-v[2:]))
                    xyxy=np.clip(np.r_[center-wh/2,center+wh/2],0,1)*440
                    score=1/(1+np.exp(-float(obj[j,y,x])))
                    # GPU sigmoid can saturate to tied float32 scores; use stored selected cell for validation of ties.
                    selected=q['selected_grid_index'];sy,sx=divmod(selected,14)
                    selected_score=1/(1+np.exp(-float(obj[j,sy,sx])))
                    assert abs(selected_score-score)<2e-6
                    if selected!=cell:
                        v=boxes[j,:,sy,sx].astype('float64');center=np.array([sx+.5+v[0],sy+.5+v[1]])/14;wh=1/(1+np.exp(-v[2:]))
                        xyxy=np.clip(np.r_[center-wh/2,center+wh/2],0,1)*440
                    assert np.allclose(xyxy,q['xyxy'],atol=.0002,rtol=1e-6)
                    assert abs(selected_score-q['score'])<2e-6
                    raw_checks+=1
                m=evaluate(preds,.5,.5);a=select_threshold(preds,CONFIG['score_threshold_candidates'],.5)
                assert m['f1']==rec['fixed_f1'] and a['f1']==rec['validation_f1'] and a['score_threshold']==rec['validation_threshold']
                ious=[float(iou_matrix([p['predictions'][0]['xyxy']],p['ground_truth']).max()) for p in preds if p['ground_truth']]
                assert abs(np.mean(ious)-rec['positive_mean_top1_iou'])<1e-12
                long.append({'encoder':arm,'policy':policy,**{k:v for k,v in rec.items() if k!='f1_by_fixed_threshold'}})
            repeat=None
            if policy=='curriculum':
                old=[r for r in read(PRIOR/f'{arm}_v1/history.json') if 'validation_f1' in r]
                differences={key:max(abs(a[key]-b[key]) for a,b in zip(history,old)) for key in ['loss','validation_f1','validation_threshold']}
                old_updates=[r for r in updates]
                prior_all=read(PRIOR/f'{arm}_v1/history.json')
                differences['all_900_training_losses']=max(abs(a['loss']-b['loss']) for a,b in zip(old_updates,prior_all))
                repeat={'max_absolute_differences':differences,'exact':all(v==0 for v in differences.values())}
                assert repeat['exact'],'Curriculum reproduction failed; do not attribute effects to sampling alone'
            sm={key:stability(history,key) for key in ['fixed_f1','validation_f1','positive_mean_top1_iou']}
            byupdate={r['update']:r for r in history}
            boundary={str(b):{k:byupdate[b+50][k]-byupdate[b][k] for k in ['fixed_f1','validation_f1','positive_mean_top1_iou']} for b in [300,600]}
            summaries[label]={'stability_final_stage':sm,'boundary_changes':boundary,'best_update':summary['best_update'],
                'best_validation_f1':summary['best_validation_f1'],'final_fixed_f1':history[-1]['fixed_f1'],
                'final_adaptive_f1':history[-1]['validation_f1'],'test':read(out/'test_metrics.json'),
                'curriculum_reproduction':repeat,'threshold_trajectory':[r['validation_threshold'] for r in history]}
            audit[label]={'updates':900,'optimizer_steps':900,'durable_exit':0,'raw_decoded_predictions_verified':raw_checks,
                'init_sha256':summary['initial_head_sha256'],'sampling_sha256':summary['sample_order_sha256'],'repeat':repeat}
    assert audit['qwen_curriculum']['init_sha256']==audit['qwen_full_random']['init_sha256']
    assert audit['mobilenet_curriculum']['init_sha256']==audit['mobilenet_full_random']['init_sha256']
    assert audit['qwen_curriculum']['sampling_sha256']==audit['mobilenet_curriculum']['sampling_sha256']
    assert audit['qwen_full_random']['sampling_sha256']==audit['mobilenet_full_random']['sampling_sha256']
    effects={}
    for arm in CONFIG['encoders']:
        a=summaries[f'{arm}_curriculum']['stability_final_stage'];b=summaries[f'{arm}_full_random']['stability_final_stage']
        effects[arm]={}
        for key in a:
            old=a[key]['mean_absolute_successive_change'];new=b[key]['mean_absolute_successive_change']
            effects[arm][key]={'curriculum':old,'full_random':new,'relative_reduction':None if old==0 else 1-new/old}
    write(run/'comparison.json',{'utc':utc(),'summaries':summaries,'sampling_effect':effects,'preflight':read(run/'preflight.json'),
        'single_seed':True,'real_f1':None,'inference_scope':'synthetic cached-feature V1 only'})
    with (run/'validation_curves.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(long[0]));writer.writeheader();writer.writerows(long)
    profile={key:{'rows':len(long),'missing':sum(r.get(key) is None for r in long),
        'range':[min(r[key] for r in long if r.get(key) is not None),max(r[key] for r in long if r.get(key) is not None)]}
        for key in ['update','fixed_f1','validation_f1','positive_mean_top1_iou','cell_switch_fraction']}
    write(run/'data_profile.json',{'groups':4,'checkpoints_per_group':18,'independent_seeds':1,'columns':profile,
        'note':'same validation384 repeated; checkpoints are not independent replicates'})
    plot(run,long)
    lines=['# 渐进课程与全池随机采样对照','',
        '两种模型均使用相同 V1 定位头、固定缓存特征、相同初始化和900步预算。唯一训练干预是采样政策。旧数据1536训练/384验证/384测试，不含新合成图或真实训练。',
        '', '主要波动指标：650—900步共6次验证，固定置信度0.5、IoU≥0.5的定位F1，相邻差值绝对值均值。以下均换算为百分点；越小越平稳。', '',
        '| 模型 | 原课程波动 | 全池随机波动 | 相对减少 | 原课程末步F1 | 随机末步F1 |','|---|---:|---:|---:|---:|---:|']
    for arm in CONFIG['encoders']:
        e=effects[arm]['fixed_f1'];a=summaries[f'{arm}_curriculum'];b=summaries[f'{arm}_full_random']
        lines.append(f'| {arm} | {e["curriculum"]*100:.2f} | {e["full_random"]*100:.2f} | {e["relative_reduction"]*100:.1f}% | {a["final_fixed_f1"]*100:.2f}% | {b["final_fixed_f1"]*100:.2f}% |')
    lines+=['','## 证据与解释边界','',
        '原渐进组重跑与旧结果的900个训练loss、18次验证F1和所选阈值逐项完全相同；组内初始化一致，验证原始密集输出逐图反算核对。',
        f'两政策最后300批次完全相同：{read(run/"preflight.json")["last_300_batches_identical_between_policies"]}。若末段表现不同，源自前600步的训练历史和优化器状态，不是末段验证集或批次顺序差异。',
        '此对照检验当前“样本池扩张+难度上限”课程整体，不能分离难度排序和早期重复曝光各自的贡献。两组都保留原学习率；不能据此证明学习率、定位头、数据多样性均无问题。',
        '单种子描述性结果，无显著性检验；18个检查点相互相关，不能当18个独立实验。波动统计还包含学习趋势。合成父形态训练3/验证1/测试1，不能据此推断真实极光F1。',
        'best与final测试结果保存在comparison.json；测试集此前已用，不是盲测。本次未做真实推理和真实完整F1。',
        '','## 固定阈值与原每步阈值选择规则','',
        '| 模型 | 政策 | 固定0.5末段均值 | 固定0.5末段SD | 原阈值规则末段波动 | 忽略分数的平均IoU末段波动 |',
        '|---|---|---:|---:|---:|---:|']
    for label,s in summaries.items():
        arm,policy=label.split('_',1);t=s['stability_final_stage']
        lines.append(f'|{arm}|{policy}|{100*t["fixed_f1"]["mean"]:.2f}%|{100*t["fixed_f1"]["sd_population_descriptive"]:.2f}点|{100*t["validation_f1"]["mean_absolute_successive_change"]:.2f}点|{t["positive_mean_top1_iou"]["mean_absolute_successive_change"]:.4f}|')
    text='\n'.join(lines)+'\n';(run/'实验结论.md').write_text(text,encoding='utf-8')
    table='<table><tr><th>模型/采样</th><th>步数</th><th>固定0.5 F1</th><th>每步选阈值F1</th><th>阈值</th><th>正样本平均IoU</th></tr>'
    for r in long:table+=f'<tr><td>{r["encoder"]}/{r["policy"]}</td><td>{r["update"]}</td><td>{r["fixed_f1"]:.4f}</td><td>{r["validation_f1"]:.4f}</td><td>{r["validation_threshold"]}</td><td>{r["positive_mean_top1_iou"]:.4f}</td></tr>'
    table+='</table>'
    doc='<!doctype html><meta charset="utf-8"><title>课程采样对照</title><style>body{font:16px/1.65 system-ui;max-width:1250px;margin:30px auto;padding:20px}img{width:100%}pre{white-space:pre-wrap}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:5px}tr:nth-child(even){background:#f4f6f8}</style>'
    doc+='<h1>当前渐进课程 vs 全训练池随机采样</h1><p>单种子26，V1定位头，合成数据；18个检查点。所有曲线未平滑，未将检查点当独立重复，无误差条。</p><img src="figures/curves.png"><pre>'+html.escape(text)+'</pre>'+table
    (run/'课程对照报告.html').write_text(doc,encoding='utf-8')
    write(run/'integrity_audit.json',{'utc':utc(),'status':'PASS','groups':audit,'updates_total':3600,
        'new_encoder_forwards':0,'real_inference':0,'raw_validation_decode_checks':27648,
        'outputs_sha256':{p.name:sha(p) for p in [run/'comparison.json',run/'validation_curves.csv',run/'实验结论.md',run/'课程对照报告.html']},
        'semantic_or_accuracy_pass_claimed':False})
    print(json.dumps({'effects':effects,'audit':'PASS','report':str(run/'课程对照报告.html')},ensure_ascii=False),flush=True)

def plot(run,long):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    skill=Path('C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure')
    sys.path.insert(0,str(skill/'scripts'))
    from visual_qa import audit_layout
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42})
    folder=run/'figures';folder.mkdir()
    write(folder/'figure_contract.json',{'purpose':'show raw validation trajectories under paired sampling policies without assuming stability outcome',
        'panels':['fixed threshold F1','per-checkpoint threshold-selected F1','positive top1 mean IoU ignoring score'],
        'layout':'2 encoders x 3 metrics','backend':'matplotlib','size_inches':[12,7],
        'units':'fractions0to1','uncertainty':'one seed; no confidence bands','formats':['PNG300dpi','SVG','PDF','grayscalePNG'],
        'source_data':'validation_curves.csv','alternative':'tables preserve all18checkpoints; no bar summaries hiding trajectories'})
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for row,arm in enumerate(CONFIG['encoders']):
        for col,(key,title) in enumerate([('fixed_f1','F1: fixed score 0.5'),('validation_f1','F1: adaptive score threshold'),('positive_mean_top1_iou','Positive top1 mean IoU (all scores)')]):
            ax=axes[row,col]
            for policy,color,style,marker in [('curriculum','#0072B2','-','o'),('full_random','#D55E00','--','s')]:
                data=[r for r in long if r['encoder']==arm and r['policy']==policy]
                ax.plot([r['update'] for r in data],[r[key] for r in data],label=policy,color=color,linestyle=style,marker=marker,markersize=3,linewidth=1.25)
            for x in [300,600]:ax.axvline(x,color='.5',linestyle=':',linewidth=.8)
            ax.set(title=f'{arm.upper()}: {title}',xlabel='Optimizer updates',ylabel='F1' if col<2 else 'Mean IoU',ylim=(0,1),xlim=(0,925))
            ax.grid(alpha=.2);ax.set_xticks([0,300,600,900])
            if row==0 and col==0:ax.legend(loc='lower right',fontsize=8)
    fig.suptitle('Sampling-policy comparison | seed 26 | synthetic validation n=384 | no smoothing',fontsize=11)
    fig.savefig(folder/'curves.png',dpi=300);fig.savefig(folder/'curves.svg');fig.savefig(folder/'curves.pdf')
    issues=audit_layout(fig);write(folder/'layout_audit.json',{'issues':issues,'no_missing_glyphs':not any(x[0]=='FAIL' for x in issues)})
    if any(x[0]=='FAIL' for x in issues):raise RuntimeError('Figure missing glyph/layout failure')
    plt.close(fig)
    from PIL import Image
    with Image.open(folder/'curves.png') as im:im.convert('L').save(folder/'curves_grayscale.png',dpi=(300,300))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);main(Path(p.parse_args().run))
