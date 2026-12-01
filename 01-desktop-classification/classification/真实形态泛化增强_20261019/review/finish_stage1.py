"""Package only after real numeric/export/actual-view checks, same-author scope."""
import sys,zipfile
from pathlib import Path
sys.dont_write_bytecode=True
ROOT=Path(__file__).absolute().parent.parent
sys.path.insert(0,str(ROOT/'code'))
from study import *


def main():
    binding=verify_binding()
    numeric=read(ROOT/'review/numeric_audit.json');exports=read(ROOT/'review/export_audit.json')
    visual=read(ROOT/'review/actual_visual_review.json')
    assert numeric['status']=='PASS_LOCAL_NUMERIC_AUDIT' and exports['status']=='PASS_LOCAL_EXPORTS_AND_ACTUAL_PDFFONTS'
    assert visual['actual_final_views']==14 and len(visual['views'])==14
    for v in visual['views']:
        assert v['actually_opened'] and v['verdict']=='PASS';verify(v['file'])
    assert read(ROOT/'results/launcher_exit.json')['exit_code']==0
    summary=read(ROOT/'results/summary.json');assert numeric['summary']['sha256']==sha(ROOT/'results/summary.json')
    assert numeric['exact_training_steps']==summary['actual_optimizer_executions']==5400
    old=summary['mean_and_sample_sd'][CONTROL];new=summary['mean_and_sample_sd'][ARM]
    delta=new['f1']['mean']-old['f1']['mean'];diff=summary['paired_differences']
    direction='三微调种子的F1变化方向均为正。' if all(r['f1_change']>0 for r in diff) else '三个微调种子的变化并非全部为正，不能声称稳定改善。'
    effect=('本轮增强提高了这批历史内部OOF的平均F1。' if delta>0 else '本轮增强没有提高这批历史内部OOF的平均F1。')+direction
    lines=['# 真实形态泛化增强：第一阶段结果','',effect,'',
        f'固定score>=0.3、NMS0.3、严格IoU>0.5、final600。原448对照平均F1为{old["f1"]["mean"]:.4%}，增强为{new["f1"]["mean"]:.4%}，变化{delta*100:+.2f}个百分点。',
        '', '| 微调seed | 对照TP/FP/FN | 增强TP/FP/FN | 对照F1 | 增强F1 | F1变化（百分点） |',
        '|---|---:|---:|---:|---:|---:|']
    for seed in SEEDS:
        c=next(r for r in summary['seed_metrics'] if r['arm']==CONTROL and r['seed']==seed)
        n=next(r for r in summary['seed_metrics'] if r['arm']==ARM and r['seed']==seed)
        lines.append(f'| {seed} | {c["tp"]}/{c["fp"]}/{c["fn"]} | {n["tp"]}/{n["fp"]}/{n["fn"]} | {c["f1"]:.2%} | {n["f1"]:.2%} | {(n["f1"]-c["f1"])*100:+.2f} |')
    lines += ['',f'平均precision：{old["precision"]["mean"]:.2%}→{new["precision"]["mean"]:.2%}；平均recall：{old["recall"]["mean"]:.2%}→{new["recall"]["mean"]:.2%}。',
        '', '每seed先池化39图45框，不平均foldF1。三个是共同预训练源的微调种子，历史图多次探索过；这些结果不是新事件/专家新标注/外部盲测，也不能用正图FP证明部署负图误报表现。',
        '', '## 漏检与中心响应','', '| 诊断（135次重复GT呈现） | 原448 | 增强448 |','|---|---:|---:|']
    for category,label in [('detected','严格IoU检出'),('iou_compatible_raw_below_0.3','raw-top10有合格IoU但低分'),('no_iou_compatible_top10','raw-top10无合格IoU'),('competition_or_nms','匹配竞争/NMS')]:
        vals=[numeric['miss_diagnosis'][arm]['counts'].get(category,0) for arm in (CONTROL,ARM)]
        lines.append(f'| {label} | {vals[0]} | {vals[1]} |')
    for key,label in [('positive_cell_mean','GT指定中心格平均响应'),('persistent_all3_missed','三seed持续漏掉的已有GT数')]:
        vals=[numeric['miss_diagnosis'][arm][key] for arm in (CONTROL,ARM)]
        lines.append(f'| {label} | {vals[0]:.4f} | {vals[1]:.4f} |')
    lines += ['', '135是同45框重复三seed，不是135个独立目标。raw候选诊断使用GT事后匹配，不是部署推理规则；指定中心格响应也不是候选峰值分数。IoU系列按固定框重算，不以放宽标准冒充算法收益。',
        '', '## 这次改变了什么','', '仅改变真实训练图的有界外观/位置/尺度增强：80%概率启用，gamma、增益、偏置、单色噪声、轻微模糊、scale0.9–1.1、平移±4%。全部框同步，不裁掉或删除目标。',
        '', '沿用原448结构、源初始化、AdamW1e-4、600步、real4/micro2、原aux224几何回放与每step真实样本顺序。DINO编码器冻结。没有局部二次确认器、额外推理、多项架构/损失变化或阈值搜索。',
        '', '## 实际复核与保留内容','', 'CUDA正式9×600=5400次更新，另有3次单列的合成预检更新。全9final先锁定再推理。启动/退出、journal、200/400/600checkpoint/final、原始NPZ及全部SHA保留。',
        '', '同作者本地数值检查：9finalCPU严格reload、5400配对真实样本/auxSHA/增强参数、21600次框坐标与日期排除、234OOF独立DP匹配与NPZ解码、各IoU/中心指标。增强像素仅抽样重建每run的1/200/400/600共36批144图，不能声称全21600像素重建。',
        '', '3科学图+4预选病例，最终彩灰14视图实际打开，并保存逐项观察与SHA；PNG300DPI/PDF/SVG保留，实际MiKTeX pdffonts检查7PDF，无Type3。程序自检不替代实际读图。',
        '', '这些检查由同一作者实施，不是独立审阅者P2。状态应为LOCAL_STAGE_COMPLETE_PENDING_INDEPENDENT_REVIEW，不是整个科研项目最终完成。',
        '', '## 后续','', '保留本次增强结果与原448结果，继续用户已批准的完整形态成对合成学习对照。第二阶段另建冻结计划并控制预算，不能把它混入本轮后将收益归因给增强，也不保证提升或论文分区。39图已反复开发，需要新的日期/专家确认数据支持最终泛化结论。',
        '', '源表：results/seed_metrics.csv、fold_metrics.csv、iou_metrics.csv、center_metrics.csv、paired_differences.csv、oof_source.csv；诊断：review/gt_diagnosis.csv；完整来源见results/复现清单.json。']
    report=ROOT/'reports/阶段1结果报告.md';assert not report.exists();report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    reproducibility=dict(created_utc=utc_now(),binding=entry(ROOT/'results/binding.json'),formal_protocol=entry(ROOT/'protocol.json'),scope=SCOPE,
        status='LOCAL_STAGE_COMPLETE_PENDING_INDEPENDENT_REVIEW',independent_P2=False,
        code=[entry(p) for p in sorted((ROOT/'code').glob('*.py'))],data=[entry(p) for p in sorted((ROOT/'data').rglob('*.json'))],
        finals=summary['finals'],control_references=read(ROOT/'data/control_references.json'),
        source_images=[dict(id=r['id'],path=r['path'],sha256=r['sha256']) for r in records()],
        results=[entry(p) for p in sorted((ROOT/'results').glob('*')) if p.is_file()],
        numeric=entry(ROOT/'review/numeric_audit.json'),visual=entry(ROOT/'review/actual_visual_review.json'),exports=entry(ROOT/'review/export_audit.json'),
        report=entry(report),formal_updates=5400,preflight_synthetic_updates=3,full_pixel_reconstruction=False,
        files=[entry(p) for p in sorted((ROOT/'reports/figures').iterdir()) if p.is_file()])
    atomic_json(ROOT/'results/复现清单.json',reproducibility)
    package=ROOT/'reports/stage1_reproducibility_snapshot.zip';assert not package.exists()
    with zipfile.ZipFile(package,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        include=[ROOT/'protocol.json',ROOT/'实验说明.md',ROOT/'review/后续检查说明.md',report,ROOT/'results/复现清单.json']
        for name in ['code','data','reports/figures']:include += [p for p in (ROOT/name).rglob('*') if p.is_file()]
        include += [p for p in (ROOT/'results').glob('*') if p.is_file()]
        include += [p for p in (ROOT/'review').glob('*') if p.is_file() and p.suffix in ('.py','.json','.csv','.sha256','.txt')]
        for p in sorted(set(include),key=str):z.write(p,str(p.relative_to(ROOT)))
        for r in records():z.write(r['path'],'provided_images/'+r['id']+Path(r['path']).suffix)
        for r in read(ROOT/'results/oof_records.json')['records']:
            z.write(r['center_heatmap'],f'cached_maps/{r["arm"]}/fold_{r["fold"]}/seed_{r["seed"]}/{r["id"]}.npz')
    with zipfile.ZipFile(package) as z:assert z.testzip() is None
    acceptance=dict(status='LOCAL_STAGE_COMPLETE_PENDING_INDEPENDENT_REVIEW',created_utc=utc_now(),same_author=True,independent_P2=False,
        report=entry(report),reproducibility=entry(ROOT/'results/复现清单.json'),snapshot=entry(package),binding_sha256=binding,
        formal_optimizer_executions=5400,actual_final_views=14,actual_font_checked_pdfs=7,no_Type3=True,
        control_mean_f1=old['f1']['mean'],new_mean_f1=new['f1']['mean'],delta_f1=delta,new_event_validation=False,
        source_weights_and_all_large_checkpoints='Retained at original signed paths; snapshot includes data/plans/maps/reports, not the large weights.')
    immutable(ROOT/'review/local_stage_acceptance.json',acceptance)
    print(json.dumps(acceptance,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
