import csv
import json
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
import torch
from geometry import ARMS,SPLITS,dump,group,sha
from models import make_model
from prepare_study import state_sha

ROOT=Path(__file__).resolve().parent


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def manual_f1(y,p):
    y=np.asarray(y,bool);p=np.asarray(p,bool)
    tp=int((y&p).sum());tn=int((~y&~p).sum());fp=int((~y&p).sum());fn=int((y&~p).sum())
    pos=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
    neg=2*tn/(2*tn+fp+fn) if 2*tn+fp+fn else 0.
    return dict(tp=tp,tn=tn,fp=fp,fn=fn,f1=pos,macro_f1=(pos+neg)/2)


def main():
    if (ROOT/'复现清单.json').exists():raise RuntimeError('Already finalized')
    config=json.loads((ROOT/'protocol.json').read_text(encoding='utf-8'))
    result=ROOT/'results';status=json.loads((result/'status.json').read_text(encoding='utf-8'))
    if status['status']!='computations_complete_pending_local_audit':raise RuntimeError('Formal process not complete')
    from run_study import metrics,verify
    verify()
    lock=json.loads((result/'finals_lock.json').read_text(encoding='utf-8'))
    if len(lock['runs'])!=18 or lock['actual_optimizer_steps']!=6480:raise AssertionError('Run plan differs')
    plans=np.load(ROOT/'data'/'batch_plans.npz',allow_pickle=False)
    recorded=rows(result/'metrics.csv')
    if len(recorded)!=126:raise AssertionError('Expected all126 fixed split/run metric rows')
    lookup={(r['arm'],int(r['seed']),r['split']):r for r in recorded}
    datasets={s:np.load(ROOT/'data'/(s+'.npz'),allow_pickle=False) for s in SPLITS}
    rebuilt=0
    for split,count in SPLITS.items():
        data=datasets[split]
        for i in range(count):
            reconstructed,info=group(split,i)
            for key,array in reconstructed.items():
                if not np.array_equal(array,data[key][i]):raise AssertionError('Frozen program group reconstruction differs')
            rebuilt+=1
        print(f'AUDIT_DATA {split} {count}',flush=True)
    batch_count=0;init_checks={};predictions_checked=0
    for run in lock['runs']:
        arm,seed=run['arm'],run['seed']
        path=ROOT/run['final']
        if sha(path)!=run['file_sha256']:raise AssertionError('Final checkpoint changed')
        initial=make_model(arm,seed)
        if state_sha(initial)!=run['initial_sha256']:raise AssertionError('Actual initial state differs')
        initial.load_state_dict(torch.load(path,map_location='cpu',weights_only=False)['model'],strict=True)
        if state_sha(initial)!=run['state_sha256']:raise AssertionError('Strict final reload differs')
        if arm in ('C_path','D_local_edit','E_global_edit','F_wrong_edit'):
            init_checks.setdefault(seed,set()).add(run['initial_sha256'])
        directory=path.parent
        if sha(directory/'batches.jsonl')!=run['batch_log_sha256']:raise AssertionError('Batch history differs')
        batch_rows=[json.loads(x) for x in (directory/'batches.jsonl').read_text(encoding='utf-8').splitlines()]
        if len(batch_rows)!=360:raise AssertionError('Step count differs')
        for step,line in enumerate(batch_rows):
            if line['step']!=step+1 or not np.array_equal(line['group_indices'],plans[str(seed)][step]):
                raise AssertionError('Paired sample order differs')
            batch_count+=1
        saved=np.load(result/'predictions'/f'{arm}_seed{seed}.npz',allow_pickle=False)
        for split,count in SPLITS.items():
            prob=saved[split];data=datasets[split]
            if prob.shape!=(count,2,24) or not np.isfinite(prob).all() or np.any((prob<0)|(prob>1)):
                raise AssertionError('Invalid prediction cache')
            fresh=metrics(prob,data);old=lookup[arm,seed,split]
            for name,value in fresh.items():
                if abs(value-float(old[name]))>1e-8:raise AssertionError('Pooled source metric reconstruction differs')
            # Independently recompute confusion arithmetic for primary classification/support.
            c=manual_f1(data['labels'].max(-1)>0,(prob>=.5).any(-1));a=manual_f1(data['labels']>0,prob>=.5)
            if abs(c['macro_f1']-float(old['image_macro_f1']))>1e-10 or abs(a['f1']-float(old['atom_f1']))>1e-10:
                raise AssertionError('Independent F1 arithmetic differs')
            predictions_checked+=count*2
        print(f'AUDIT_RUN {arm} seed{seed}',flush=True)
    if any(len(v)!=1 for v in init_checks.values()):raise AssertionError('CDEF initialization not common')
    differences=[]
    for seed in config['seeds']:
        d=lookup['D_local_edit',seed,'test_order'];c=lookup['C_path',seed,'test_order'];e=lookup['E_global_edit',seed,'test_order']
        differences.append(dict(seed=seed,D_J=float(d['J']),C_J=float(c['J']),E_J=float(e['J']),
                                D_minus_C=float(d['J'])-float(c['J']),D_minus_E=float(d['J'])-float(e['J']),
                                IID_macro_D_minus_C=float(lookup['D_local_edit',seed,'test_iid']['image_macro_f1'])-
                                                    float(lookup['C_path',seed,'test_iid']['image_macro_f1'])))
    mean_DC=float(np.mean([r['D_minus_C'] for r in differences]));mean_DE=float(np.mean([r['D_minus_E'] for r in differences]))
    iid_delta=float(np.mean([r['IID_macro_D_minus_C'] for r in differences]))
    wins=sum(r['D_minus_C']>0 for r in differences)
    gate={'D_over_C_3pp':mean_DC>=.03,'D_over_E_2pp':mean_DE>=.02,'at_least2seed_wins':wins>=2,'IID_drop_not_over2pp':iid_delta>=-.02}
    passed=all(gate.values())
    summary={}
    for split in SPLITS:
        summary[split]={}
        for arm in ARMS:
            rs=[lookup[arm,seed,split] for seed in config['seeds']]
            summary[split][arm]={name:dict(mean=float(np.mean([float(r[name]) for r in rs])),
                                         min=float(min(float(r[name]) for r in rs)),max=float(max(float(r[name]) for r in rs)))
                                 for name in ('image_macro_f1','image_positive_f1','atom_f1','J','program_box_f1',
                                              'unaffected_probability_drift','affected_probability_contrast')}
    dump(result/'summary.json',summary)
    dump(result/'paired_seed_differences.json',dict(records=differences,mean_D_minus_C=mean_DC,mean_D_minus_E=mean_DE,
                                                  mean_IID_macro_delta=iid_delta,seed_wins=wins))
    dump(result/'mechanism_decision.json',dict(status='preliminary_gate_pass' if passed else 'gate_failed_stop_candidate',
                                             gate=gate,primary='test_order',mean_J_D_minus_C=mean_DC,mean_J_D_minus_E=mean_DE,
                                             no_automatic_real_training=True,real_aurora_f1=None,originality_proven=False,
                                             reason='All preregistered conditions pass; only worth further replication' if passed else
                                                    'Localized edit rule did not satisfy the fixed incremental-value criteria; no retuning'))
    dump(result/'local_numeric_audit.json',dict(status='PASS_same_author_full_reconstruction',independent=False,
                                              data_groups_rebuilt=rebuilt,actual_optimizer_steps_verified=batch_count,
                                              formal_finals_strictly_reloaded=18,CDEF_paired_initialization=True,
                                              graph_predictions_recounted=predictions_checked,metric_rows_recomputed=126,
                                              CPU_preflight_optimizer_updates=3,formal_optimizer_updates=6480,
                                              real_images_used=0,source_and_old_binding_unchanged=True))
    names={'A_bag':'A 无边统计模型','B_gnn':'B 标准消息传递','C_path':'C 普通路径模型',
           'D_local_edit':'D 局部结构编辑约束','E_global_edit':'E 整图编辑约束','F_wrong_edit':'F 错误影响集合(诊断)'}
    table=['| 组 | 图像macro-F1均值 | 原子支持F1均值 | 联合J均值 | J三seed范围 | 程序框F1(次要) |',
           '|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        r=summary['test_order'][arm]
        table.append(f"| {names[arm]} | {r['image_macro_f1']['mean']:.4f} | {r['atom_f1']['mean']:.4f} | {r['J']['mean']:.4f} | "
                     f"{r['J']['min']:.4f}–{r['J']['max']:.4f} | {r['program_box_f1']['mean']:.4f} |")
    paired=['| seed | C联合J | D联合J | E联合J | D−C | D−E |','|---:|---:|---:|---:|---:|---:|']
    for r in differences:paired.append(f"| {r['seed']} | {r['C_J']:.4f} | {r['D_J']:.4f} | {r['E_J']:.4f} | {r['D_minus_C']:+.4f} | {r['D_minus_E']:+.4f} |")
    general=['| 测试 | C联合J | D联合J | E联合J |','|---|---:|---:|---:|']
    for split in ('test_iid','test_order','test_angle','test_gap','test_clutter'):
        general.append('| '+split+' | '+' | '.join(f"{summary[split][arm]['J']['mean']:.4f}" for arm in ('C_path','D_local_edit','E_global_edit'))+' |')
    conclusion=('候选通过预注册的初步增量门槛，但尚不能宣称创新、真实迁移或通用性。' if passed else
                '候选未通过预注册门槛，本轮停止这项局部编辑约束，不追加权重/阈值/种子搜索，也不据此进入真实训练。')
    report=f'''# 局部结构编辑约束：机制对照报告

{conclusion}

本轮是几何观测层的程序实验，不是照片识别、自然涡旋分类或真实定位F1。已完成6组×3seed×360更新，6480正式优化器步；CPU预检3次更新另外记录，不作为正式初始化。全部18份final360锁定后才对任何划分做正式预测；dev没有用于选权重、规则或阈值。

## 方法和最接近工作

候选D与普通路径模型C、整图编辑约束E、错误影响集合F完全同架构/初始化/成对样本顺序。唯一差别是训练目标。输入是24已知圆弧原子及两种遍历方向，而不是从真实图像自动得到的骨架。共享每原子logit经max聚合给出图像类别，sigmoid>=.5原子给出空间支持；没有独立整图分类旁路。

候选增加受影响原子的正负版本logit margin，以及未受影响原子概率一致性。完整公式、来源、限制在方法草案.md。margin、MSE、MIL、路径聚合均不是新工具；这一组合是否构成有区别贡献没有被本实验或定向检索证明。

[PathNN原论文](https://proceedings.mlr.press/v202/michel23a.html)已经聚合简单路径。本轮路径MLP仅是轻量有界路径基线，不是原论文复现，不能声称已经击败PathNN。
[CVPR2026合成来源梯度监督](https://openaccess.thecvf.com/content/CVPR2026/html/Nagano_Learning_from_Synthetic_Data_via_Provenance-Based_Input_Gradient_Guidance_CVPR_2026_paper.html)关注前景来源梯度；本轮检验局部关系编辑响应，并未复现或比较其原模型。投稿前仍需要完整合理近邻比较。

## 数据与公平性

- 训练384成对组，开发96组，五种测试各128组；共1120组/2240图观测。每组两版本同划分。每个图有两个8段结构及8干扰原子，局部内在曲率/弧长/置信度逐原子匹配，只改变第一结构的组织。
- 程序目标定义是8段路径内至少3段连续同向弯曲；训练正类为4+4反向弯曲，主测试为未见3+3+1+1次序，负类最长同向连续不超过2。它不等于自然极光类别定义，不将真实圆环、半口或S重标。
- 同组未编辑原子的观测严格不变，但编辑可改变其候选邻居，因此“未受影响输出稳定”仍需学习。影响集合/原子对应由生成程序额外提供给D/F；普通训练也使用相同图及逐原子类别，但没有这些配对影响监督。不能将结果称为完全相同监督信息下的纯架构优越性。
- 全部组获得相同位置、端点、方向、曲率、长度和置信度观测。A无边，B标准三层均值消息传递，C/D/E/F相同简单路径MLP。A/B参数量不同，详见finals_lock.json；未假称跨架构容量完全匹配。
- 总空间包围范围等全局几何没有完全匹配，模型可能利用它；这与固定局部属性的关系变化同在。没有RGB渲染、真实亮度、未见渲染器或真实骨架噪声测试，不能把几何扰动结果外推为真实域鲁棒性。

## 预注册主测试结果

固定阈值.5，J=(图像binary macro-F1+原子正类支持F1)/2。三seed是同分布训练重复，不是独立外部事件。图像正图占多数，所以单独报告macro-F1，避免恒预测正类也得到较高正类F1。框由选中原子候选连接分量的观测几何范围给出，程序框F1仅次要，严格IoU>.5一对一匹配。

{chr(10).join(table)}

{chr(10).join(paired)}

预注册门槛：D相对C联合J均值至少+.03、相对E至少+.02，至少2/3seed优于C，IID图像macro-F1均值降幅不超过.02。实际D−C={mean_DC:+.6f}，D−E={mean_DE:+.6f}，胜C的seed={wins}/3，IID macro差={iid_delta:+.6f}。逐条件判定：{json.dumps(gate,ensure_ascii=False)}。不使用其他测试替换主测试。

## 其他固定测试

{chr(10).join(general)}

test_angle为未见55–70度转角，test_gap为更大端点观测误差，test_clutter把干扰原子靠近未编辑结构端点。全部数字及局部响应、未编辑漂移、原子TP/FP/FN、程序框TP/FP/FN在metrics.csv，全部原子概率在predictions/*.npz。F只作错误对应诊断，其失败不是新规则有效的证据。

## 实际核验

全部1120程序组逐数组重建；6480步日志与冻结批次计划逐步比较，C/D/E/F每seed初始化相同。18份final严格加载并核验完整stateSHA，2240×18={predictions_checked}个图观测概率缓存有限值检查并重算全部126行指标，分类与支持F1另以独立混淆算式复核。同作者本地审计，不称独立P2。

正式运行墙钟约{status['wall_seconds']:.1f}秒；未生成新图库，未接触39真实图用于本轮学习或计分，旧binding哈希保持不变。全部源/配置/数据/初始及最终权重/预测签名在复现清单.json。运行结束后不自动启动第三轮或真实训练，暂停的自动化保持暂停。

## 这次能说明和不能说明的事

这是一项“候选局部编辑约束是否比同数据普通训练和整图编辑监督更有用”的可否证检验。{conclusion}

高程序分数本身不是创新。即使通过，仍须查明收益是否由具体约束、更多结构监督或普通正则化解释，补充分支/连线不确定性的图像前端、同等合理方法比较、真实少标注效率和未见日期评估。当前没有达到可宣称新通用视觉模型或顶会投稿完成的证据。
'''
    (ROOT/'机制对照报告.md').write_text(report,encoding='utf-8')
    verify()
    status.update(status='complete_local_mechanism_pilot',gate_passed=passed,independent=False,
                  real_aurora_f1=None,automatic_continuation=False)
    dump(result/'status.json',status)
    files={str(p.relative_to(ROOT)).replace('\\','/'):dict(sha256=sha(p),bytes=p.stat().st_size)
           for p in ROOT.rglob('*') if p.is_file() and p.name!='复现清单.json'}
    total=sum(v['bytes'] for v in files.values())
    if total>config['limits']['artifact_bytes']:raise AssertionError('Artifact budget exceeded')
    dump(ROOT/'复现清单.json',dict(status='complete_local_mechanism_pilot',files=files,total_bytes_excluding_manifest=total,
                                manifest_self_hash_excluded=True,written_utc=datetime.now(timezone.utc).isoformat(),
                                formal_updates=6480,preflight_CPU_updates=3,real_images_used=0,independent=False))
    print(json.dumps(dict(status='AUDIT_PASS_COMPLETE',gate_passed=passed,D_minus_C=mean_DC,D_minus_E=mean_DE,
                          files=len(files),bytes=total)),flush=True)


if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--verify']:
        m=json.loads((ROOT/'复现清单.json').read_text(encoding='utf-8'))
        for name,value in m['files'].items():
            if sha(ROOT/name)!=value['sha256'] or (ROOT/name).stat().st_size!=value['bytes']:raise AssertionError(name)
        print(json.dumps(dict(status='FINAL_MANIFEST_PASS',files=len(m['files']))))
    else:main()
