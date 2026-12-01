"""Package only after real numeric/export/actual-view checks; no independent P2 claim."""
import sys,zipfile
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent;sys.path.insert(0,str(ROOT/'code'))
from study import *

def main():
    binding=verify_binding();require_space()
    numeric=read(ROOT/'review/numeric_audit.json');exports=read(ROOT/'review/export_audit.json');visual=read(ROOT/'review/actual_visual_review.json')
    assert numeric['status']=='PASS_LOCAL_NUMERIC_AUDIT' and exports['status']=='PASS_LOCAL_EXPORTS_AND_ACTUAL_PDFFONTS'
    assert visual['actual_final_views']==len(visual['views'])==14
    for v in visual['views']:assert v['actually_opened'] and v['verdict']=='PASS';verify(v['file'])
    assert read(ROOT/'results/launcher_exit.json')['exit_code']==0
    s=read(ROOT/'results/summary.json');assert numeric['summary']['sha256']==sha(ROOT/'results/summary.json')
    assert numeric['exact_training_steps']==s['actual_optimizer_executions']==s['formal_logical_updates']==5400
    old=s['mean_and_sample_sd'][CONTROL];new=s['mean_and_sample_sd'][ARM];delta=new['f1']['mean']-old['f1']['mean']
    sign=all(r['f1_change']>0 for r in s['paired_differences'])
    conclusion=('完整路径辅助学习提高了这批历史内部OOF的平均F1。' if delta>0 else '完整路径辅助学习没有提高这批历史内部OOF的平均F1。')
    conclusion+=('三个微调种子均有提高。' if sign else '三个微调种子的变化并非全部为正，不能称为稳定改善。')
    lines=['# 完整形态配对学习：第二阶段结果','',conclusion,'',
        f'原448对照平均F1为{old["f1"]["mean"]:.4%}，本轮为{new["f1"]["mean"]:.4%}，变化{delta*100:+.2f}个百分点。固定final600、score>=0.3、NMS0.3、严格IoU>0.5。',
        '', '| 微调seed | 原448 TP/FP/FN | 本轮 TP/FP/FN | 对照F1 | 本轮F1 | F1变化（百分点） |','|---|---:|---:|---:|---:|---:|']
    totals={a:{k:0 for k in ('tp','fp','fn')} for a in (CONTROL,ARM)}
    for seed in SEEDS:
        o=next(r for r in s['seed_metrics'] if r['arm']==CONTROL and r['seed']==seed);n=next(r for r in s['seed_metrics'] if r['arm']==ARM and r['seed']==seed)
        for arm,row in ((CONTROL,o),(ARM,n)):
            for k in totals[arm]:totals[arm][k]+=row[k]
        lines.append(f'| {seed} | {o["tp"]}/{o["fp"]}/{o["fn"]} | {n["tp"]}/{n["fp"]}/{n["fn"]} | {o["f1"]:.2%} | {n["f1"]:.2%} | {(n["f1"]-o["f1"])*100:+.2f} |')
    lines += ['',f'平均precision {old["precision"]["mean"]:.2%}→{new["precision"]["mean"]:.2%}；recall {old["recall"]["mean"]:.2%}→{new["recall"]["mean"]:.2%}。F1样本标准差{old["f1"]["sample_sd"]:.4f}→{new["f1"]["sample_sd"]:.4f}，仅描述三次共享源微调重复。',
        '',f'三次重复合计TP/FP/FN：{totals[CONTROL]["tp"]}/{totals[CONTROL]["fp"]}/{totals[CONTROL]["fn"]}→{totals[ARM]["tp"]}/{totals[ARM]["fp"]}/{totals[ARM]["fn"]}。主指标仍是每seed先池化39图45框再平均，不能把重复的135框当独立目标。',
        '', '## 训练改变及边界','', '本轮沿用原448结构、共同G1A0初始化、真实批4/micro2、旧224合成曲线/无向方向回放、AdamW1e-4/.01和600更新。真实图没有增强，旧九个448模型直接复用。本轮仅增加四程序视图的路径实例对比损失（权重0.1、温度0.2），训练计算和程序图数量增加，因此比较的是这组辅助学习方案。',
        '', 'A0/A1同路径不同外观，B同理；A0/B0和A1/B1分别共享背景、亮度、线宽、模糊及噪声。既有检测融合特征沿16路径点取样组成有序描述符，正反遍历相似度取较高值。训练期使用已知程序路径，推理仅一次整图448，无新可学习参数或局部二次确认。',
        '', '局部曲线/方向监督保持；本轮没有直接监督物理涡量或累计转角，也没有生成真实极光mask。A/B是实例配对，不把普通弧、钩、断裂路径或未审真实图定义成自然负类。冻结DINO未更新域知识。对比学习本身已有先例（Chen等，ICML2020，https://proceedings.mlr.press/v119/chen20j.html）；本轮不声称整个合成到真实流程首创或已达到某期刊标准。',
        '', '## 固定程序任务的表示诊断','', '全部9final锁定后，对原448和本轮共18个final分别计算同64组预先锁定的程序图。下表每seed均值包含三个fold模型；组被重复使用，不是192个独立形态。它衡量四视图路径实例检索及损失，不是自然涡旋F1，也未用于权重、阈值或候选选择。',
        '', '| 条件 | seed | 路径实例检索率 | 对比损失 | 正对相似度 | 另一实例相似度 |','|---|---:|---:|---:|---:|---:|']
    diagnostic=read(ROOT/'results/synthetic_diagnostic.json')
    for r in diagnostic['summary']:
        lines.append(f'| {r["arm"]} | {r["seed"]} | {r["retrieval"]:.2%} | {r["loss"]:.4f} | {r["positive_similarity"]:.4f} | {r["other_similarity"]:.4f} |')
    retrieval_old=[r['retrieval'] for r in diagnostic['summary'] if r['arm']==CONTROL]
    retrieval_new=[r['retrieval'] for r in diagnostic['summary'] if r['arm']==ARM]
    diagnostic_note=('本次固定程序检索中，原448与本轮均为100%，检索率没有提高；本轮仅降低对比损失、扩大正对与另一实例之间的相似度间隔。该任务已经饱和，不能据此说获得了新的自然涡旋识别能力。' if all(v==1. for v in retrieval_old+retrieval_new) else '程序路径检索率及损失需要分别读取，不把间隔增大直接等同自然涡旋识别能力。')
    lines += ['', diagnostic_note,
        '', '该辅助目标区分程序路径实例，而自然目标定位需要在同类目标的外观和形态变化间保持语义一致。实例区分、断裂构造及简单背景可能与真实任务存在偏差；这是本轮负结果提示的待验证解释，不能从这一次实验断言因果来源或否定合成到真实迁移的总体路线。',
        '', '程序表示任务与真实定位需要分别判断。简单平滑背景、窄程序形态范围、稀少真实框和冻结通用编码器仍可能限制迁移；本实验不能单独证明哪项是因果原因。',
        '', '## 漏检和中心响应','', '| 诊断（同45GT重复三seed） | 原448 | 本轮 |','|---|---:|---:|']
    for key,label in [('detected','严格IoU检出'),('iou_compatible_raw_below_0.3','raw-top10有合格IoU但分数低于0.3'),('no_iou_compatible_top10','raw-top10无合格IoU'),('competition_or_nms','竞争/NMS')]:
        vv=[numeric['miss_diagnosis'][arm]['counts'].get(key,0) for arm in (CONTROL,ARM)];lines.append(f'| {label} | {vv[0]} | {vv[1]} |')
    for key,label in [('positive_cell_mean','GT指定中心格平均响应'),('persistent_all3_missed','三seed均漏掉的已有GT数')]:
        vv=[numeric['miss_diagnosis'][arm][key] for arm in (CONTROL,ARM)];lines.append(f'| {label} | {vv[0]:.4f} | {vv[1]:.4f} |')
    lines += ['', 'raw候选诊断使用GT事后匹配；GT指定格响应与候选峰值分数不同。响应抬高本身不能证明误报减少。所有IoU系列使用同一固定预测，仅改变评估容差，原IoU论文对比快照保留。',
        '', '## 两个有界阶段的保留结果','', '| 条件 | 三seed平均F1 | 备注 |','|---|---:|---|',
        f'| 原448几何回放 | {old["f1"]["mean"]:.2%} | 本轮主要对照，九模型复用 |',
        f'| 第一阶段真实增强 | {read(STAGE1/"review/local_stage_acceptance.json")["new_mean_f1"]:.2%} | 历史阶段已完整保留 |',
        f'| 第二阶段路径配对 | {new["f1"]["mean"]:.2%} | 本报告 |',
        '', '这些是39历史图45已有框、28日期组上的内部发展结果。每张OOF图的整个日期组排除于对应模型真实微调；历史样本此前已被多次查看，分组并不消除所有同源、重编码或事后研究者适应风险。不能冒充新事件/新专家标注/外部盲测，正图FP也不能证明部署负图误报。',
        '', '## 实际复核与复现','', 'GPU正式9×600=5400次更新；另有单列3次合成预检更新、0次预检真实更新。各200/400/600/final保留为精确非encoder delta；冻结encoder从签名共同源重建，完整state_dict strict=True与完整模型SHA均核验。无降精度压缩，优化器/RNG/history保留。',
        '', '同作者本地审计实际重建27阶段checkpoint与9final，检查全部5400训练顺序/aux/pair签名及日期排除；39真实图各重建一次448张量，并对5400批堆叠SHA逐一验证；1800独立程序组全部重生成，7200程序帧在三个fold中复用为21600呈现。234实际OOF缓存用单独NumPy/SciPy解码与GT-bitmask动态规划重算，所有7比较CSV、严格IoU系列和中心指标核对。1152组缓存路径描述符用独立NumPy重算配对损失/相似度/检索。审计本身未更新模型、未新增模型前向。',
        '', '3科学图+4继承预选病例的14最终彩灰视图已实际打开并保存观察/最终SHA，源CSV/PNG300DPI/PDF/SVG齐全，真实MiKTeX pdffonts检查7PDF无Type3。病例放大仅用于展示同一GT范围，整图提供完整预测，未额外执行局部推理。',
        '', '以上由同作者执行，状态为LOCAL_STAGE_COMPLETE_PENDING_INDEPENDENT_REVIEW，不是独立P2或整个科研项目最终完成。结果与全部原始缓存/权重引用保留，不隐藏不利结果。',
        '', '本次用户批准的两个有界训练改动至此完成，不自动开始第三轮搜索。若要确认真实泛化与投稿证据，需要补充独立日期/专家确认的目标及困难负例，再预注册评估与消融；本次结果不能替代它们。',
        '', '源表：results/seed_metrics.csv、fold_metrics.csv、iou_metrics.csv、center_metrics.csv、paired_differences.csv、oof_source.csv、synthetic_diagnostic.csv；诊断：review/gt_diagnosis.csv；完整SHA和恢复入口：results/复现清单.json、review/reconstruct_final.py。']
    report=ROOT/'reports/阶段2结果报告.md';assert not report.exists();report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    repro=dict(created_utc=utc_now(),status='LOCAL_STAGE_COMPLETE_PENDING_INDEPENDENT_REVIEW',independent_P2=False,
        scope=SCOPE,binding=entry(ROOT/'results/binding.json'),protocol=entry(ROOT/'protocol.json'),source=cfg()['source'],
        checkpoint_reconstruction='Use signed common source then every nonencoder tensor; strict complete-state load and full SHA. No strict=False.',
        reconstruction_script=entry(ROOT/'review/reconstruct_final.py'),code=[entry(p) for p in sorted((ROOT/'code').glob('*.py'))],
        data=[entry(p) for p in sorted((ROOT/'data').rglob('*.json'))],finals=s['finals'],control_references=read(ROOT/'data/control_references.json'),
        checkpoints=[entry(p) for p in sorted((ROOT/'results/runs').rglob('*.pt'))],
        results=[entry(p) for p in sorted((ROOT/'results').glob('*')) if p.is_file()],
        numeric=entry(ROOT/'review/numeric_audit.json'),visual=entry(ROOT/'review/actual_visual_review.json'),exports=entry(ROOT/'review/export_audit.json'),
        report=entry(report),formal_updates=5400,preflight_synthetic_updates=3,
        source_images=[dict(id=r['id'],path=r['path'],sha256=r['sha256']) for r in records()],
        figure_files=[entry(p) for p in sorted((ROOT/'reports/figures').iterdir()) if p.is_file()])
    atomic_json(ROOT/'results/复现清单.json',repro)
    package=ROOT/'reports/stage2_reproducibility_snapshot.zip';assert not package.exists();require_space()
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        include=[ROOT/'protocol.json',ROOT/'实验说明.md',ROOT/'review/后续检查说明.md',report]
        for name in ('code','data','results','reports/figures'):
            include += [p for p in (ROOT/name).rglob('*') if p.is_file()]
        include += [p for p in (ROOT/'review').glob('*') if p.is_file() and p.suffix in ('.py','.json','.csv','.sha256','.txt')]
        for p in sorted(set(include),key=str):z.write(p,str(p.relative_to(ROOT)))
        for r in records():z.write(r['path'],'provided_images/'+r['id']+Path(r['path']).suffix)
        for r in read(ROOT/'results/oof_records.json')['records']:
            if r['arm']==CONTROL:z.write(r['center_heatmap'],f'reused_control_maps/fold_{r["fold"]}/seed_{r["seed"]}/{r["id"]}.npz')
    with zipfile.ZipFile(package) as z:assert z.testzip() is None
    require_space()
    accepted=dict(status='LOCAL_STAGE_COMPLETE_PENDING_INDEPENDENT_REVIEW',created_utc=utc_now(),same_author=True,independent_P2=False,
        binding_sha256=binding,report=entry(report),reproducibility=entry(ROOT/'results/复现清单.json'),snapshot=entry(package),
        formal_optimizer_executions=5400,actual_final_views=14,actual_font_checked_pdfs=7,no_Type3=True,
        control_mean_f1=old['f1']['mean'],new_mean_f1=new['f1']['mean'],delta_f1=delta,all_three_fine_tuning_seeds_improved=sign,
        new_event_validation=False,old_files_deleted=0,completed_approved_bounded_training_stages=2,
        source_weights='Immutable common source encoder and reused full control weights remain at the signed old paths; new exact delta checkpoints included in snapshot.')
    immutable(ROOT/'review/local_stage_acceptance.json',accepted);print(json.dumps(accepted,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
