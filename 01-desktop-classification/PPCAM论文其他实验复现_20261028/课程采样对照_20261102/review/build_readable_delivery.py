"""Additive human-readable interpretation and external-legend figure; sealed run stays intact."""
from pathlib import Path
import argparse,csv,hashlib,html,json,sys

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(run):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from PIL import Image
    sys.path.insert(0,'C:/Users/DeepLearningGroup/.codex/skills/math-modeling/tools/figure/scripts')
    from visual_qa import audit_layout
    assert read(run/'completion_receipt.json')['status']=='PASS'
    with (run/'validation_curves.csv').open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    data=read(run/'comparison.json');out=run/'review/delivery_v2';out.mkdir(parents=True,exist_ok=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'svg.fonttype':'none','pdf.fonttype':42})
    fig,axes=plt.subplots(2,3,figsize=(12,7.6))
    fig.subplots_adjust(left=.065,right=.985,bottom=.075,top=.865,hspace=.40,wspace=.28)
    for row,arm in enumerate(['qwen','mobilenet']):
        for col,(key,title) in enumerate([('fixed_f1','F1: fixed score 0.5'),('validation_f1','F1: adaptive score threshold'),('positive_mean_top1_iou','Positive top1 mean IoU\n(all scores)')]):
            ax=axes[row,col]
            for policy,color,style,marker in [('curriculum','#0072B2','-','o'),('full_random','#D55E00','--','s')]:
                values=[r for r in rows if r['encoder']==arm and r['policy']==policy]
                ax.plot([int(r['update']) for r in values],[float(r[key]) for r in values],label=policy,
                    color=color,linestyle=style,marker=marker,markersize=3,linewidth=1.25)
            for x in [300,600]:ax.axvline(x,color='.5',linestyle=':',linewidth=.8)
            ax.set(title=f'{arm.upper()}: {title}',xlabel='Optimizer updates',ylabel='F1' if col<2 else 'Mean IoU',ylim=(0,1),xlim=(0,925))
            ax.grid(alpha=.2);ax.set_xticks([0,300,600,900])
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.945),ncol=2,frameon=False)
    fig.suptitle('Sampling-policy comparison | seed 26 | synthetic validation n=384 | no smoothing',y=.985,fontsize=11)
    for ext in ['png','svg','pdf']:fig.savefig(out/f'curves_reviewed.{ext}',dpi=300)
    issues=audit_layout(fig)
    assert not any(i[0]=='FAIL' for i in issues)
    plt.close(fig)
    with Image.open(out/'curves_reviewed.png') as im:im.convert('L').save(out/'curves_reviewed_grayscale.png',dpi=(300,300))
    lines=['# 当前课程确实放大了本次波动，但不是唯一来源','',
        '已完成两模型×两采样政策，共3600次定位头优化。使用旧1536张合成训练图、384张验证图和384张测试图，冻结编码器和旧缓存特征。所有实验均900步、相同初始化、AdamW学习率0.001、batch16、相同V1损失。无新合成、无真实图训练或推理，未恢复其他暂停实验。',
        '', '原渐进组与旧实验900个训练损失、18次验证F1及其阈值完全相同。两政策最后300步的批次图片和顺序也完全相同，因此末段差异由此前训练历史造成。',
        '', '“波动”预先定义为650—900步6个检查点中，固定置信度0.5、匹配IoU≥0.5的定位F1相邻差值绝对值均值。下表单位为百分点，越小越平稳；它不是F1分数，也不是去趋势后的噪声估计。', '',
        '|模型|原课程波动|全池随机波动|减少|原课程末段平均F1|全池随机末段平均F1|',
        '|---|---:|---:|---:|---:|---:|']
    for arm in ['qwen','mobilenet']:
        e=data['sampling_effect'][arm]['fixed_f1'];a=data['summaries'][arm+'_curriculum'];b=data['summaries'][arm+'_full_random']
        lines.append(f'|{arm}|{100*e["curriculum"]:.2f}|{100*e["full_random"]:.2f}|{100*e["relative_reduction"]:.1f}%|{100*a["stability_final_stage"]["fixed_f1"]["mean"]:.2f}%|{100*b["stability_final_stage"]["fixed_f1"]["mean"]:.2f}%|')
    lines+=['',
        '两种模型的末段波动均下降，支持当前采样课程对本次波动有放大作用。Qwen的末段平均F1也提高；MobileNet主要是变平稳，末段平均F1近似不变，不能笼统称全池随机在所有性能指标上更好。MobileNet末步固定阈值F1原课程78.08%、随机52.53%，也说明只挑最后一步会得到不同印象。',
        '', '全池随机从第一步就不改变训练池，仍出现明显波动；忽略分数阈值后的框IoU也变化，说明既有置信度问题，也有框本身的位置/尺度变化。课程不能解释全部问题。高学习率、定位头的耦合更新和数据形态有限仍是待检验因素，不是已证明的根因。',
        '', '## 为什么当前课程值得改','',
        '实际采样账本中，最先进入的64张平均被学习87.70次，最后进入的1024张平均3.10次，其中46张从未被抽到。全池随机覆盖1536张，各图片平均约9.38次。这不是只改变先后顺序，还严重改变了训练分布：早期小池被过度强化是合理机制假设，但本次无法把重复曝光与难度排序分开归因。',
        '', '建议先以全池随机作为稳定性基线，不继续照搬64→512→1536的硬扩张。下一次若测试稳定性，优先单独降低学习率，并保持采样和其他设置不动。未来再测渐进式学习，可保留全池样本的非零采样概率、逐步调整权重，并约束每图曝光差距；本次没有运行这些新方案。',
        '', '## 结论的适用范围','',
        '这是seed26的单次成对实验，没有多种子置信区间或显著性检验，不能否定渐进学习的一般原理。6个检查点相互相关；波动指标也包含真实学习趋势。旧数据只有3个训练设计父形态、1个验证父形态、1个测试父形态，因此不能声称真实极光定位F1提升。',
        '', '## 合成测试集读出（训练完成后一次性读出，未据此再选参）','',
        '|模型|采样|final900固定0.5 F1|原验证规则选择best的测试F1|选择步数|',
        '|---|---|---:|---:|---:|']
    for arm in ['qwen','mobilenet']:
        for policy in ['curriculum','full_random']:
            s=data['summaries'][arm+'_'+policy]
            lines.append(f'|{arm}|{policy}|{100*s["test"]["final"]["fixed"]["f1"]:.2f}%|{100*s["test"]["best"]["validation_selected_threshold"]["f1"]:.2f}%|{s["best_update"]}|')
    lines+=['','best按原合成验证F1规则和阈值候选选择；final列统一固定阈值0.5，两列口径不同，不直接横比。测试集此前已使用，并非新盲测。',
        '', '课程和随机采样的全部曲线、18次原始密集输出、预测框、状态和优化器已保留。完整性核验通过不等于准确性通过。',
        '', '原始封存报告和收据未覆盖。本页只在CPU上修正图例遮住低点及长标题裁切的展示问题，并补充解释；没有新前向或优化。']
    text='\n'.join(lines)+'\n';(out/'结果解读.md').write_text(text,encoding='utf-8')
    doc='<!doctype html><meta charset="utf-8"><title>课程采样对照结果</title><style>body{font:17px/1.75 system-ui;max-width:1200px;margin:30px auto;padding:20px}img{width:100%}pre{white-space:pre-wrap}a{color:#005ea8}</style>'
    doc+='<h1>当前课程是否造成波动？</h1><p>蓝色实线：当前课程；橙色虚线：全训练池随机采样。虚线竖线标出原课程的切换步数。无平滑、单种子、无置信带。</p><img src="curves_reviewed.png"><pre>'+html.escape(text)+'</pre><p><a href="../../课程对照报告.html">原始技术报告与全部检查点</a> · <a href="../../validation_curves.csv">曲线源数据</a></p>'
    (out/'课程对照结果.html').write_text(doc,encoding='utf-8')
    writeout={'status':'CPU_DELIVERY_CREATED','source_sha256':{str(p):sha(p) for p in [Path(__file__),run/'completion_receipt.json',run/'comparison.json',run/'validation_curves.csv',run/'review/exposure/exposure_accounting.json']},
        'display_only_change':'move legend outside data axes and wrap long IoU titles; original exports preserved','layout_issues':issues,
        'figure_visual_review':'pending actual inspection','new_model_forwards':0,'new_optimization':0,
        'outputs_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()}}
    (out/'delivery_receipt.json').write_text(json.dumps(writeout,ensure_ascii=False,indent=2),encoding='utf-8')
    print(str(out/'课程对照结果.html'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);main(p.parse_args().run)
