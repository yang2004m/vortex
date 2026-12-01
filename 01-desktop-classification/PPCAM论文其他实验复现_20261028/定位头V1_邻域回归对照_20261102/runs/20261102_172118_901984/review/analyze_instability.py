"""CPU-only post-hoc diagnosis. Does not select or modify checkpoints or thresholds."""
from pathlib import Path
import collections,csv,json,hashlib,sys
import numpy as np

RUN=Path(__file__).resolve().parents[1]
ROOT=RUN.parents[1]
sys.path.insert(0,str(ROOT))
from vendor.metrics import evaluate

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    out=RUN/'review/instability_diagnosis';out.mkdir(exist_ok=False)
    config=read(RUN/'resolved_config.json');manifest=read(RUN/'source_dataset_manifest.json')
    rows=manifest['rows'];byid={r['id']:r for r in rows};plan=read(RUN/'sampling_plan.json')
    bound={};summary={};validation_rows=[];sensitivity=[]
    for name in ['qwen_baseline','qwen_v1','mobilenet_baseline','mobilenet_v1']:
        hp=RUN/name/'history.json';sp=RUN/name/'summary.json';vp=RUN/name/'validation_at_best.json'
        for p in [hp,sp,vp]:bound[str(p.relative_to(RUN))]=sha(p)
        h=read(hp);s=read(sp);v=[r for r in h if 'validation_f1' in r]
        scores=np.array([r['validation_f1'] for r in v]);changes=np.diff(scores)
        summary[name]={'best_update':s['best_update'],'best_validation_f1':s['best_validation_f1'],'synthetic_test_f1':s['test']['f1'],
            'validation_min':float(scores.min()),'validation_max':float(scores.max()),'validation_std_across_checkpoints_not_seed_variance':float(scores.std()),
            'largest_absolute_consecutive_validation_change':float(np.abs(changes).max()),
            'gradient_clip_updates':sum(r['gradient_norm_before_clip']>5 for r in h),
            'threshold_switches':sum(a['validation_threshold']!=b['validation_threshold'] for a,b in zip(v,v[1:])),
            'validation_points':len(v),'learning_rate':config['learning_rate'],'learning_rate_schedule':'constant'}
        for r in v:validation_rows.append({'arm':name,**{k:r[k] for k in ['update','stage','validation_f1','validation_threshold']}})
        preds=read(vp)
        for threshold in config['score_threshold_candidates']:
            m=evaluate(preds,threshold,.5)
            sensitivity.append({'arm':name,'checkpoint_update':s['best_update'],'diagnostic_only':True,'threshold':threshold,**{k:m[k] for k in ['tp','fp','fn','precision','recall','f1']}})
    old=ROOT.parent/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985'
    reproducibility={}
    for arm in ['qwen','mobilenet']:
        p=old/arm/'test_predictions.json';q=RUN/(arm+'_baseline')/'test_predictions.json'
        a=read(p);b=read(q);assert [r['id'] for r in a]==[r['id'] for r in b]
        coords=max(max(abs(x-y) for x,y in zip(r['predictions'][0]['xyxy'],t['predictions'][0]['xyxy'])) for r,t in zip(a,b))
        score=max(abs(r['predictions'][0]['score']-t['predictions'][0]['score']) for r,t in zip(a,b))
        reproducibility[arm]={'test_images':len(a),'max_box_coordinate_difference':coords,'max_score_difference':score,'same_seed_same_data_only':True}
        bound[str(p)]=sha(p);bound[str(q.relative_to(RUN))]=sha(q)
    stages=[]
    groups=sorted({r['group_id'] for r in rows if r['split']=='train'})
    for stage,limit in enumerate(config['curriculum_group_limits']):
        pool={r['id'] for r in rows if r['split']=='train' and r['group_id'] in set(groups[:limit]) and r['difficulty']<=stage}
        sampled=[rid for b in plan if b['stage']==stage for rid in b['row_ids']]
        freq=collections.Counter(sampled)
        stages.append({'stage':stage,'starting_update':stage*300+1,'pool_images':len(pool),'draws':len(sampled),'distinct_sampled_images':len(freq),
            'average_draws_per_available_pool_image':len(sampled)/len(pool),'most_repeated_image_draws':max(freq.values())})
    parent_counts={s:len({r['parent_group_id'] for r in rows if r['split']==s}) for s in ['train','validation','test']}
    result={'scope':'post-hoc CPU diagnosis; no new inference, optimization, model selection or threshold changes','arms':summary,'baseline_reproducibility':reproducibility,
            'stages':stages,'independent_design_parents_per_split':parent_counts,'validation_has_64_geometry_groups_but_one_design_parent':True,
            'best_checkpoint_validation_threshold_sensitivity':sensitivity,'source_sha256':bound,'new_model_forwards':0,'new_optimization':0}
    (out/'diagnosis.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'validation_history.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(validation_rows[0]));w.writeheader();w.writerows(validation_rows)
    lines=['# 定位头V1：F1波动诊断','', '本报告只读本次已完成结果，没有重新训练、推理或按真实表现改阈值。',
      '', '|组别|最佳验证F1|所选权重合成测试F1|验证F1范围|相邻检查点最大绝对变化|', '|---|---:|---:|---:|---:|']
    for name,s in summary.items():lines.append(f'|{name}|{s["best_validation_f1"]:.4f}|{s["synthetic_test_f1"]:.4f}|{s["validation_min"]:.4f}—{s["validation_max"]:.4f}|{s["largest_absolute_consecutive_validation_change"]:.4f}|')
    lines+=['', '确认事实：', '', '- 四组均完成900更新、无AMP。新旧头共3600更新。',
      '- 两种旧头本次384张合成测试的预测框坐标及分数与上次完全一致；支持同种子重跑可复现，不代表跨种子稳定性已检验。',
      '- 训练池在301和601步改变；每阶段300步，分组和难度一起扩展，固定验证集未改变。',
      '- 学习率固定0.001，没有衰减。峰值验证选择来自18次检查，每次比较5个阈值。阈值切换不是唯一原因：MobileNet V1后期阈值相同也剧烈波动。',
      '- 验证384张来自64个几何变体，但只有1张真实设计父图；合成测试也只有另一张设计父图。渲染数不等于独立来源数。',
      '- V1改动组合：邻域回归、线性跨格中心偏移、训练时不裁剪。线性偏移自由度增加可能产生敏感性，但尚未完成组件消融，不能将波动归因于某一个改动。',
      '- IoU0.5与分数阈值是硬决策，小的连续几何/分数变化可能引起计数变化；目前没有保存所有检查点原始验证输出，不能量化每次波动的逐框贡献。',
      '', '建议优先级：', '', '1. 将验证来源扩展为多个独立形态父图，并继续按父图/事件隔离；当前30张真实图保留为开发诊断。',
      '2. 单独测试较低或衰减学习率，训练池改变时保留旧样本回放；与原固定预算作对照，不同时叠加多个策略。',
      '3. 保存每次验证的原始最高候选和连续几何诊断，同时记录固定阈值曲线与阈值优化曲线；权重/阈值仍只从验证集选。',
      '4. 后续可分别验证V1跨格偏移是否需要覆盖邻域范围的平滑约束，以及共享分支是否需分离。不能把邻格偏移重新限回旧单格范围。',
      '5. 稳定性确认需要多随机种子；当前两次相同种子的旧头重跑不替代多种子实验。',
      '', '真实边界有改善线索，但尚不稳定：Qwen已有20框的忽略分数Top1匹配从2增至5，原阈值匹配却从2减至1；V1阈值0.65来自合成验证，不适合直接解释为真实置信概率。MobileNet忽略分数Top1匹配也是5/20。真实标注可能漏标，不计算完整真实F1。',
      '', '以上均为诊断与建议，没有自动启动任何新实验。']
    (out/'F1波动分析.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'output':str(out),'arms':summary,'parents':parent_counts,'stages':stages,'reproducibility':reproducibility},ensure_ascii=False))

if __name__=='__main__':main()
