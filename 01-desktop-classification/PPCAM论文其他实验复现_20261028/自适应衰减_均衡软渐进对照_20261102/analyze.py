"""CPU-only factorial report, dense-output and LR-control audit. No model forwards."""
from pathlib import Path
import argparse,csv,hashlib,html,json,itertools,sys
import numpy as np
from experiment import ROOT,OLD,CONFIG,read,write,sha,utc,make_plans
from adaptive_lr import LRControl,aggregate_validation_loss,json_lr_state
from vendor.metrics import evaluate,select_threshold,iou_matrix

def stability(history,key):
    x=np.array([r[key] for r in history if r['update'] in CONFIG['primary_stability_window']]);assert len(x)==6
    return {'mean':float(x.mean()),'sd_descriptive':float(x.std()),'mean_absolute_successive_change':float(np.abs(np.diff(x)).mean())}

def audit_group(run,arm,policy,mode,plans):
    import torch
    from model_v1 import loss_function
    label=f'{arm}_{policy}_{mode}';out=run/label
    history=read(out/'history.json');s=read(out/'summary.json')
    assert [r['update'] for r in history]==list(range(50,901,50))
    journal=[json.loads(x) for x in (out/'journal.jsonl').read_text(encoding='utf-8').splitlines()]
    starts=[r for r in journal if r['event']=='batch_started'];updates=[r for r in journal if r['event']=='update_completed']
    assert [r['attempt'] for r in starts]==list(range(1,901)) and [r['update'] for r in updates]==list(range(1,901))
    reused=(run/f'{label}_reuse.json').exists()
    if reused:
        reuse=read(run/f'{label}_reuse.json');ex=reuse['original_process_exit']
        assert ex['durable_wait'] and ex['exit_code'] in [0,1]
        assert sha(out/'journal.jsonl')==reuse['source_group_sha256']['journal.jsonl']
        if ex['exit_code']==1:
            assert reuse['cpu_only_summary_repair'] and journal[-1]['event']=='validation' and journal[-1]['update']==900
        else:assert journal[-1]['event']=='worker_exit' and journal[-1]['exit_code']==0
    else:
        assert journal[-1]['event']=='worker_exit' and journal[-1]['exit_code']==0
        ex=read(run/f'{label}_process_exit.json');assert ex['durable_wait'] and ex['exit_code']==0
    digest=hashlib.sha256()
    for e in plans[policy]:digest.update(json.dumps(e['row_ids'],separators=(',',':')).encode())
    assert s['sample_order_sha256']==digest.hexdigest()
    assert s['counters']=={'train_head_forward_images':14400,'validation_head_forward_images':6912,'test_head_forward_images':768,'new_encoder_forward_images':0}
    opt=torch.optim.SGD([torch.nn.Parameter(torch.zeros(()))],lr=CONFIG['learning_rate']);control=LRControl(opt,mode,CONFIG)
    hby={r['update']:r for r in history};raw_checks=0;raw_loss_checks=0
    manifest=read(run/'dataset_manifest.json')['rows'];byid={r['id']:r for r in manifest}
    for u in updates:
        assert u['learning_rate_used']==opt.param_groups[0]['lr']
        if u['update'] in hby:
            rec=hby[u['update']];decision=control.step(rec['validation_loss'])
            assert all(rec[k]==v for k,v in decision.items()),'Recorded LR decision differs from scheduler replay'
    cp=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
    assert cp['state']['updates']==900 and all(int(v['step'])==900 for v in cp['optimizer']['state'].values())
    assert cp['lr_control']==control.state_dict()
    assert json_lr_state(cp['lr_control'])==s['lr_control']
    assert all(k in cp for k in ['torch_rng','cuda_rng','numpy_rng','python_rng'])
    del cp
    for rec in history:
        u=rec['update'];preds=read(out/'validation_predictions'/f'step_{u:04}.json')
        assert len(preds)==384 and {r['id'] for r in preds}=={r['id'] for r in manifest if r['split']=='validation'}
        with np.load(out/'raw_validation'/f'step_{u:04}.npz',allow_pickle=False) as z:
            obj=z['objectness_logits'];boxes=z['raw_boxes']
        assert obj.shape==(384,1,14,14) and boxes.shape==(384,4,14,14)
        maxscores=1/(1+np.exp(-np.clip(obj[:,0].reshape(384,-1).max(1),-80,80)))
        for j,p in enumerate(preds):
            q=p['predictions'][0];y,x=divmod(q['selected_grid_index'],14);v=boxes[j,:,y,x].astype(float)
            center=np.array([x+.5+v[0],y+.5+v[1]])/14;wh=1/(1+np.exp(-np.clip(v[2:],-80,80)))
            xyxy=np.clip(np.r_[center-wh/2,center+wh/2],0,1)*440
            assert np.allclose(xyxy,q['xyxy'],atol=.0002,rtol=1e-6) and abs(float(maxscores[j])-q['score'])<2e-6
            assert p['ground_truth']==byid[p['id']]['boxes'];raw_checks+=1
        recomputed=[]
        with torch.no_grad():
            for start in range(0,384,16):
                rs=[byid[p['id']] for p in preds[start:start+16]]
                value,_=loss_function(torch.from_numpy(obj[start:start+16]),torch.from_numpy(boxes[start:start+16]),rs,'v1',CONFIG)
                recomputed.append((float(value),sum(bool(r['boxes']) for r in rs)))
        val=aggregate_validation_loss(recomputed)
        assert abs(val-rec['validation_loss'])<.0005*max(1.,abs(val));raw_loss_checks+=1
        fixed=evaluate(preds,.5,.5);selected=select_threshold(preds,CONFIG['score_threshold_candidates'],.5)
        assert fixed['f1']==rec['fixed_f1'] and selected['f1']==rec['validation_f1'] and selected['score_threshold']==rec['validation_threshold']
        ious=[float(iou_matrix([p['predictions'][0]['xyxy']],p['ground_truth']).max()) for p in preds if p['ground_truth']]
        assert abs(np.mean(ious)-rec['positive_mean_top1_iou'])<1e-12
    return history,{'status':'PASS','updates':900,'durable_exit':ex['exit_code'],'reused_prior_training':reused,'raw_prediction_checks':raw_checks,
        'validation_loss_checks':raw_loss_checks,'LR_and_EMA_replay':'PASS','optimizer_and_RNG':'PASS',
        'initial_sha':s['initial_head_sha256'],'sampling_sha':s['sample_order_sha256'],
        'final_lr':history[-1]['learning_rate_next'],'LR_reductions':sum(r['lr_reduced'] for r in history)},s

def main(run):
    import torch
    torch.set_num_threads(4)
    rows=read(run/'dataset_manifest.json')['rows'];plans,sampling=make_plans(rows)
    histories={};audits={};summaries={};long=[]
    for arm,policy,mode in itertools.product(CONFIG['encoders'],CONFIG['policies'],CONFIG['lr_modes']):
        label=f'{arm}_{policy}_{mode}'
        h,a,s=audit_group(run,arm,policy,mode,plans);histories[label]=h;audits[label]=a
        summaries[label]={'encoder':arm,'policy':policy,'lr_mode':mode,'stability':stability(h,'fixed_f1'),
            'adaptive_f1_stability':stability(h,'validation_f1'),'IoU_stability':stability(h,'positive_mean_top1_iou'),
            'best_update':s['best_update'],'best_validation_f1':s['best_validation_f1'],
            'final_fixed_f1':h[-1]['fixed_f1'],'final_lr':a['final_lr'],'LR_reductions':a['LR_reductions'],
            'test':read(run/label/'test_metrics.json')}
        for r in h:long.append({'encoder':arm,'policy':policy,'lr_mode':mode,**{k:v for k,v in r.items() if k!='f1_by_fixed_threshold'}})
        print('AUDIT PASS '+label,flush=True)
    for arm in CONFIG['encoders']:
        aa=[audits[f'{arm}_{p}_{m}'] for p,m in itertools.product(CONFIG['policies'],CONFIG['lr_modes'])]
        assert len({a['initial_sha'] for a in aa})==1
    for policy in CONFIG['policies']:
        assert len({audits[f'{a}_{policy}_{m}']['sampling_sha'] for a,m in itertools.product(CONFIG['encoders'],CONFIG['lr_modes'])})==1
    contrasts={}
    for arm in CONFIG['encoders']:
        def measure(p,m,k):return summaries[f'{arm}_{p}_{m}']['stability'][k]
        contrasts[arm]={}
        for policy in CONFIG['policies']:
            a=measure(policy,'fixed','mean_absolute_successive_change');b=measure(policy,'plateau','mean_absolute_successive_change')
            contrasts[arm][policy]={'plateau_minus_fixed_mean_F1':measure(policy,'plateau','mean')-measure(policy,'fixed','mean'),
                'plateau_minus_fixed_wobble':b-a,'relative_wobble_reduction':None if a==0 else 1-b/a}
        contrasts[arm]['difference_in_differences_mean_F1']=(measure('soft_curriculum','plateau','mean')-measure('soft_curriculum','fixed','mean'))-(measure('uniform','plateau','mean')-measure('uniform','fixed','mean'))
    write(run/'comparison.json',{'summaries':summaries,'LR_contrasts_within_policy':contrasts,'sampling':sampling,'single_seed':True,'real_f1':None})
    with (run/'validation_curves.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(long[0]));writer.writeheader();writer.writerows(long)
    profile={k:{'missing':sum(r[k] is None for r in long),'range':[min(r[k] for r in long if r[k] is not None),max(r[k] for r in long if r[k] is not None)]}
        for k in ['fixed_f1','validation_f1','positive_mean_top1_iou','validation_loss','validation_loss_ema','learning_rate_used','learning_rate_next']}
    write(run/'data_profile.json',{'rows':len(long),'groups':8,'checkpoints_per_group':18,'independent_seeds':1,'columns':profile})
    plot(run,long)
    lines=['# 自适应衰减与均衡软渐进：运行结果','',
        '2种冻结编码器×2种均衡采样×2种学习率模式，共8组、7200次优化。全部使用旧合成数据/缓存特征；没有真实图训练或推理。',
        '每组逐图总曝光相同，9或10次；固定学习率/衰减组的批次相同且初始化相同。逐图原始输出、完整验证损失聚合、学习率调度及EMA状态已CPU核对。复用组/新增组计数及原始退出码分别记录，未伪填失败退出为0。',
        '', '波动=650—900步6次验证固定置信度0.5/IoU0.5定位F1相邻绝对变化均值。均值与波动同时看，不能把低分平线当成功。', '',
        '|模型|采样|LR模式|末段平均F1|末段波动(百分点)|最终LR|衰减次数|',
        '|---|---|---|---:|---:|---:|---:|']
    for label,s in summaries.items():
        lines.append(f'|{s["encoder"]}|{s["policy"]}|{s["lr_mode"]}|{100*s["stability"]["mean"]:.2f}%|{100*s["stability"]["mean_absolute_successive_change"]:.2f}|{s["final_lr"]:.7f}|{s["LR_reductions"]}|')
    lines+=['','## 同一采样下比较衰减的贡献','', '|模型|采样|平均F1改变(百分点)|波动改变(百分点)|波动相对减少|','|---|---|---:|---:|---:|']
    for arm in CONFIG['encoders']:
        for policy in CONFIG['policies']:
            e=contrasts[arm][policy];reduction=e['relative_wobble_reduction']
            lines.append(f'|{arm}|{policy}|{100*e["plateau_minus_fixed_mean_F1"]:+.2f}|{100*e["plateau_minus_fixed_wobble"]:+.2f}|{"未定义" if reduction is None else f"{100*reduction:.1f}%"}|')
    lines+=['', '正的F1变化代表平均F1提高；负的波动改变代表更平稳。自适应LR可能不触发或不改善，程序不预设结论。',
        '', '## 合成测试集（非新盲测）','', '|组|final900固定0.5 F1|原验证选择best的测试F1|best步数|','|---|---:|---:|---:|']
    for label,s in summaries.items():lines.append(f'|{label}|{100*s["test"]["final"]["fixed"]["f1"]:.2f}%|{100*s["test"]["best"]["validation_selected_threshold"]["f1"]:.2f}%|{s["best_update"]}|')
    lines+=['','best只按原合成验证F1规则选择。final固定阈值和best选择阈值口径不同，两列不直接比较。测试不参与LR决策或重新调参。',
        '本次为单种子描述性控制实验；检查点相互相关，无多种子置信区间。旧合成数据只有训练3/验证1/测试1设计父形态，不能据此声称真实极光F1提高。',
        '新软渐进并非原硬扩池课程：全训练池从每遍历起点均可抽到，只温和调整次序；新全池采样也为无放回，故新旧实验差异不能全算在LR上。',
        '完整性PASS仅确认来源/计数/读出一致，不代表准确性或语义PASS。']
    text='\n'.join(lines)+'\n';(run/'结果说明.md').write_text(text,encoding='utf-8')
    table='<table><tr><th>组</th><th>步数</th><th>固定F1</th><th>原阈值规则F1</th><th>val loss EMA</th><th>LR used→next</th></tr>'
    for r in long:table+=f'<tr><td>{r["encoder"]}/{r["policy"]}/{r["lr_mode"]}</td><td>{r["update"]}</td><td>{r["fixed_f1"]:.4f}</td><td>{r["validation_f1"]:.4f}</td><td>{r["validation_loss_ema"]:.4f}</td><td>{r["learning_rate_used"]:.7f} → {r["learning_rate_next"]:.7f}</td></tr>'
    doc='<!doctype html><meta charset="utf-8"><title>自适应衰减与软渐进对照</title><style>body{font:16px/1.7 system-ui;max-width:1450px;margin:25px auto;padding:15px}img{width:100%}pre{white-space:pre-wrap}td,th{border:1px solid #ccc;padding:4px}table{border-collapse:collapse;width:100%}</style>'
    doc+='<h1>自适应衰减 × 均衡软渐进</h1><p>蓝色=全池均衡随机，橙色=均衡软渐进；实线=固定学习率，虚线=自适应衰减。单种子，18个原始检查点，无平滑F1或置信带。</p><img src="figures/curves.png"><pre>'+html.escape(text)+'</pre>'+table+'</table>'
    (run/'自适应衰减对照报告.html').write_text(doc,encoding='utf-8')
    reused_updates=sum(900 for v in audits.values() if v['reused_prior_training'])
    write(run/'integrity_audit.json',{'utc':utc(),'status':'PASS','groups':audits,'updates_total':7200,'new_updates':7200-reused_updates,'reused_updates':reused_updates,'raw_prediction_checks':55296,
        'validation_loss_checks':144,'new_encoder_forwards':0,'new_audit_model_forwards':0,'new_audit_optimization':0,
        'outputs_sha256':{p.name:sha(p) for p in [run/'comparison.json',run/'validation_curves.csv',run/'自适应衰减对照报告.html',run/'结果说明.md']},
        'curve_visual_review':'pending actual human/assistant inspection; automated layout only'})
    print('ALL CPU AUDITS PASS; '+str(run/'自适应衰减对照报告.html'),flush=True)

def plot(run,long,fixture=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    sys.path.insert(0,'C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
    from visual_qa import audit_layout
    folder=run/'figures';folder.mkdir()
    write(folder/'figure_contract.json',{'purpose':'show learning rate intervention, learning trajectory and geometry without presuming success',
        'layout':'2encodersx4metrics','backend':'matplotlib','size_inches':[15,8.5],
        'n':'one seed,384samevalidationimages,18correlatedcheckpoints per group','uncertainty':'no CI or independent replicate claim',
        'source_data':'validation_curves.csv','exports':['png300dpi','svg','grayscalePNG']})
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none'})
    fig,axes=plt.subplots(2,4,figsize=(15,8.5));fig.subplots_adjust(left=.05,right=.985,bottom=.08,top=.82,hspace=.40,wspace=.32)
    for row,arm in enumerate(CONFIG['encoders']):
        for col,(key,title) in enumerate([('fixed_f1','F1: fixed score0.5'),('positive_mean_top1_iou','Positive top1 mean IoU'),('validation_loss_ema','Validation loss EMA'),('learning_rate_next','LR for subsequent steps')]):
            ax=axes[row,col]
            for policy,mode in itertools.product(CONFIG['policies'],CONFIG['lr_modes']):
                data=[r for r in long if r['encoder']==arm and r['policy']==policy and r['lr_mode']==mode]
                ax.plot([r['update'] for r in data],[r[key] for r in data],label=f'{policy}/{mode}',color='#0072B2' if policy=='uniform' else '#D55E00',
                    linestyle='-' if mode=='fixed' else '--',marker='o' if mode=='fixed' else 's',markersize=2.5,linewidth=1.1)
            ax.set(title=f'{arm.upper()}\n{title}',xlabel='Optimizer updates',xlim=(0,925));ax.grid(alpha=.2);ax.set_xticks([0,300,600,900])
            if col<2:ax.set_ylim(0,1)
            elif col==2:ax.set_ylim(bottom=0)
            else:ax.set_yscale('log');ax.set_ylim(.000008,.0012)
    handles,labels=axes[0,0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False)
    title='SIMULATED DATA - LAYOUT CHECK ONLY - NO EXPERIMENT RESULTS' if fixture else 'Balanced sampling x LR control | seed26 | synthetic validation384 | one seed, no confidence bands'
    fig.suptitle(title,y=.99,fontsize=11)
    issues=audit_layout(fig)
    write(folder/'layout_audit.json',{'issues':issues})
    if any(x[0] in ['FAIL','WARN'] for x in issues):raise RuntimeError('Figure layout requires repair: '+str(issues))
    fig.savefig(folder/'curves.png',dpi=300);fig.savefig(folder/'curves.svg');plt.close(fig)
    with Image.open(folder/'curves.png') as im:im.convert('L').save(folder/'curves_grayscale.png',dpi=(300,300))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);main(p.parse_args().run)
