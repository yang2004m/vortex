"""Assemble a bounded-stage report and reproducibility inventory from evidence."""
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import zipfile
import numpy as np
import audit_results_v1 as a


def main():
    root=a.ROOT;review=root/'review'
    numerical=a.read(review/'numeric_audit_v1.json')
    visual=a.read(review/'actual_visual_review_v1.json')
    exports=a.read(review/'export_audit_v2.json')
    assert numerical['status']=='PASS_LOCAL_NUMERIC_AUDIT'
    assert visual['status']=='PASS_LOCAL_ACTUAL_FINAL14VIEW_REVIEW' and visual['final_views']==14
    assert exports['status']=='PASS_EXPORTS_AND_ACTUAL_FONTS' and exports['strict_exit_code']==0
    for x in visual['views']+exports['files']:a.verify(x)
    assert a.sha(root/'results/binding.json')==a.EXPECTED_BINDING
    bound=a.transaction(root/'results/binding.json')
    for x in bound['files']:a.verify(x)
    summary=a.read(root/'results/summary.json');miss=a.read(review/'miss_analysis_v1.json')
    rows=a.read(root/'results/oof_records.json')['records']
    means=summary['mean_and_sample_sd'];old,new=(means[x] for x in a.ARMS)
    selected=summary['seed_metrics']
    avg=lambda arm,key:float(np.mean([r[key] for r in selected if r['arm']==arm]))
    mean_center=lambda arm,key:float(np.mean([r[key] for r in summary['supplementary_center_metrics'] if r['arm']==arm]))
    text=['# 高分辨率真实定位对照：本轮结果与边界','',
          f"固定置信度阈值0.30、NMS0.30、严格IoU>0.50下，448适配的三个微调种子平均F1为 **{new['f1']['mean']:.2%}**，224回放对照为 **{old['f1']['mean']:.2%}**，提高{100*(new['f1']['mean']-old['f1']['mean']):.2f}个百分点。三个种子均高于70%，但这只是既有39图的历史内部探索结果。",'',
          '**状态：9个新模型/5400步训练、统一评估、本地数值重算、14个最终彩灰视图及导出字体检查完成。尚未进行新的独立审阅者P2，也未进行新事件盲测；不签发整个科研项目的final complete。**','',
          '## 原标准下的逐种子结果','',
          '|微调种子|输入方案|TP|FP|FN|Precision|Recall|F1|','|---:|---|---:|---:|---:|---:|---:|---:|']
    for seed in a.SEEDS:
        for arm,label in zip(a.ARMS,('224复用','448适配')):
            r=next(r for r in selected if r['arm']==arm and r['seed']==seed)
            text.append(f"|{seed}|{label}|{r['tp']}|{r['fp']}|{r['fn']}|{r['precision']:.2%}|{r['recall']:.2%}|{r['f1']:.2%}|")
    text += ['',f"每个种子均先池化全部39张OOF图的计数再计算F1=2TP/(2TP+FP+FN)，不是平均三折F1。每次45个标注目标的平均漏检从{avg(a.ARMS[0],'fn'):.2f}降到{avg(a.ARMS[1],'fn'):.2f}；平均FP从{avg(a.ARMS[0],'fp'):.2f}增加到{avg(a.ARMS[1],'fp'):.2f}。平均精确率{old['precision']['mean']:.2%}→{new['precision']['mean']:.2%}，召回率{old['recall']['mean']:.2%}→{new['recall']['mean']:.2%}。",'',
             '## 框大小与真正未覆盖的区别','',
             f"补充的“预测框中心在GT内、一对一匹配”F1从{mean_center(a.ARMS[0],'f1'):.2%}提高到{mean_center(a.ARMS[1],'f1'):.2%}；此数值不是IoU框检测F1，不能替换主指标。三个种子都严格漏掉的目标19→9，三个种子都严格检出的目标15→30；按中心标准，三个种子都未覆盖的目标16→7。",'',
             '以下只改变匹配IoU，不改变预测、置信度、NMS或权重。IoU同时受中心偏移和框范围影响，不能单独解释成大小误差。完整原坐标框、分数、原图SHA和源NPZ均保留。','',
             '|严格匹配条件|224平均F1|448平均F1|','|---|---:|---:|']
    for t in a.IOUS:
        values=[np.mean([x['f1'] for x in summary['supplementary_iou_metrics'] if x['arm']==arm and x['strict_iou']==t]) for arm in a.ARMS]
        text.append(f'|IoU>{t:g}|{values[0]:.2%}|{values[1]:.2%}|')
    text += ['',
             f"未按阈值过滤的每图前10候选对GT中心的平均覆盖率为{miss['persistent'][a.ARMS[1]]['raw_center_coverage_mean']:.2%}。这使用GT回看且包含大量未确认候选，只能说明候选覆盖上限，不能称为模型真实召回率或F1。",'',
             '## 实际改了什么','',
             '224控制直接复用已锁定9个回放模型，新训练3日期折×3微调种子，共9个448模型，每个固定600更新，真实batch4/micro2、辅助合成batch2、AdamW1e-4。所有新模型固定final600锁定后才推理真实留出图；每张图的整日期组均不参与对应模型微调。预训练来源和每步真实抽样/辅助缓存与224配对。冻结DINOv2 S/14，只更新细节分支、adapter、解码器与头部。', '',
             '448输入将DINO网格16×16变为32×32，检测输出56×56变为112×112。wh保留224参考像素单位，448解码乘2；负focal项乘1/4维持查询密度归一；局部峰窗口从3变5维持相对范围。因此本轮是整套分辨率适配约定的比较，不能把全部收益因果地归给像素增多这一项。两臂更新数相同，FLOPs不同。', '',
             '合成回放仍只监督曲线/无向双角方向，没有辅助合成检测loss，也没有本轮新增真实mask/曲线或新专家空间标签。没有实施路径连接/累计转向的新推理模块，不将本轮工程改进冒充已证实的新算法首创。', '',
             '## 检查证据','',
             f"另一套位掩码动态规划重算234条两臂OOF、10种IoU、中心指标及逐折/逐种子计数，重新从117个新NPZ解码；核验9个源/final/初始化/冻结编码器SHA、CPU strict reload、全部5400抽样与缓存配对、每次600步、优化器状态及事务签名。检查了{numerical['checked_bound_files']}个签名文件入口，并从源合成定义重建256张保留测试的目标，重算9组缓存的曲线/方向指标及检测计数。",'',
             '本次数值复核为CPU缓存与strict reload检查，没有额外新CUDA复推；训练程序的原评估确实使用CUDA。匹配算法与作者原SciPy分配不同，但复核代码仍是同一作者编写，不能冒充独立审阅者P2。', '',
             '7幅图的最终彩色/灰度14个视图已实际打开检查。配对图首次有26/42种子文字重叠，旧版本保存在review/figure_history/v1，已改成种子形状图例并复读两视图；数值源CSV字节未改。实际MiKTeX pdffonts对7个PDF均返回0并列出完整已嵌入TrueType字体，无Type3；严格导出审计返回0。MiKTeX本地缓存重命名权限警告仍原样留在工具日志，不隐去；它未阻止字体表和文件检查。', '',
             '## 预选病例与剩余问题','',
             '四病例训练前按原图SHA排序选定，固定展示seed2026。病例1两臂均检出，主要是分数变化；病例2补回第二个框；病例3仍因过宽/偏移而严格计FP+FN，保留这一失败；病例4从未检出变为匹配。不能用四个示例估计整体效果。', '',
             '后续应固定保存本轮预测与主指标，单独预注册局部候选确认/框修正对照；尤其检查新增误报与仍漏掉的7个中心目标。任何候选分类训练只能使用训练日期内的数据；未审48张不得当负图，真实负样本应有可追溯标签或人工核验。新事件和完整负图的验证优先于继续反复在39张图上追阈值。', '',
             '39图45框被历史上多次查看和用于多轮设计；28日期组不等于28个独立物理事件，同事件/重编码及预训练域接近风险仍存在。三个是共享同一预训练源的微调种子，并非三个独立预训练。当前正图上的FP仅相对于已有框定义，不能推断部署负图误报率。原数据、原划分、既有结果与叫停图库均未改动或恢复。', '',
             '## 文件','',
             '- 主数值：results/seed_metrics.csv、fold_metrics.csv、iou_metrics.csv、center_metrics.csv、oof_records.json、oof_source.csv。',
             '- 逐GT诊断：review/missed_gt_comparison_v1.csv、miss_analysis_v1.json。',
             '- 本地复核：review/numeric_audit_v1.json、actual_visual_review_v1.json、export_audit_v2.json。',
             '- 复现：results/复现清单.json；轻量存档不打包大权重，原位置SHA在清单中。','']
    for name,label in [('paired_metrics','逐种子主指标'),('iou_tolerance','框匹配容差'),('target_coverage','全部目标覆盖')]+[(f'case_{i}',f'预选病例{i}') for i in range(1,5)]:
        text += [f'### {label}','',f'![{label}](figures/{name}.png)','']
    report=root/'reports/本轮结果与后续安排.md';assert not report.exists();report.write_bytes(('\n'.join(text)+'\n').encode())
    # Keep weights/checkpoints at their original paths. Their byte SHAs were
    # actually verified by the just-completed numeric audit; do not duplicate GBs.
    checkpoint_refs=[]
    for directory in sorted((root/'results/runs').glob('fold_*/seed_*/checkpoints')):
        idx=a.read(directory/'resume.json')
        for x in idx['checkpoints']:
            p=directory/x['file'];checkpoint_refs.append(dict(path=str(p),sha256=x['sha256'],bytes=p.stat().st_size))
        p=directory/'final.pt';checkpoint_refs.append(dict(path=str(p),sha256=idx['final']['sha256'],bytes=p.stat().st_size))
    assert len(checkpoint_refs)==63
    files=[]
    for p in sorted(root.rglob('*')):
        if not p.is_file() or p.suffix=='.pt':continue
        relative=p.relative_to(root).as_posix()
        if relative.startswith(('review/mplconfig/','review/miktex_profile/')):continue
        if relative in ('review/work_status.json','review/milestones.json'):continue
        if relative.startswith('review/postprocess_') and p.suffix=='.log':continue
        files.append(a.entry(p))
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),status='LOCAL_STAGE_INVENTORY_NOT_INDEPENDENT_ACCEPTANCE',
                  root=str(root),training_binding=a.entry(root/'results/binding.json'),source_sha256=a.SOURCE_SHA,
                  protocol=a.entry(root/'protocol.json'),local_files=files,checkpoint_files_verified_by_numeric_audit=checkpoint_refs,
                  external_pinned_inputs=bound['dependencies'],numerical_audit=a.entry(review/'numeric_audit_v1.json'),
                  actual_visual_review=a.entry(review/'actual_visual_review_v1.json'),export_audit=a.entry(review/'export_audit_v2.json'),
                  python=r'D:\CodexEnvs\classification\python.exe',environment=bound['environment'],
                  budget=dict(formal_updates=5400,actual_recorded_formal_executions=5400,synthetic_preflight_optimizer_calls=7,new_models=9,reused_models=9),
                  original_training_command=a.read(root/'launch.json')['command'],do_not_relaunch_completed_original=True,
                  safe_verification_command=[r'D:\CodexEnvs\classification\python.exe','-B',str(root/'code/train_resolution.py'),'verify'],
                  portability='Absolute path binding and pinned external asset/checkpoint references: requires original host paths or explicitly re-bound clean reproduction; compact archive does not contain external large pretrained weights or full training caches.',
                  independent_P2=False,new_event_validation=False)
    a.write_json(root/'results/复现清单.json',manifest)
    archive=root/'reports/highres448_local_stage_snapshot_20261019.zip';assert not archive.exists()
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for x in files:
            p=Path(x['path']);z.write(p,p.relative_to(root).as_posix())
        z.write(root/'results/复现清单.json','results/复现清单.json')
        for r in a.read(root/'data/legacy39.json')['records']:
            z.write(r['path'],'original_images/'+r['id']+Path(r['path']).suffix)
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    local=dict(status='LOCAL_STAGE_COMPLETE_PENDING_INDEPENDENT_REVIEW',same_author=True,independent_P2=False,
               completed_utc=datetime.now(timezone.utc).isoformat(),training_binding_sha256=a.EXPECTED_BINDING,
               report=a.entry(report),reproducibility=a.entry(root/'results/复现清单.json'),compact_archive=a.entry(archive),
               formal_updates=5400,actual_executions=5400,final_actual_views=14,strict_export_exit0=True,no_Type3=True,
               primary_mean_f1=new['f1']['mean'],previous_mean_f1=old['f1']['mean'],new_event_validation=False,
               no_automatic_next_training=True)
    a.write_json(review/'local_stage_acceptance_v1.json',local)
    print(json.dumps(dict(status=local['status'],report=str(report),archive=local['compact_archive'],mean_f1=local['primary_mean_f1']),ensure_ascii=False),flush=True)


if __name__=='__main__':main()
