"""Post hoc descriptive records after a passed fixed-screen audit. No new experiment."""
import sys,json
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).absolute().parent))
import audit_phase as a

LABELS={a.CONTROL:'原448对照',a.ARMS[0]:'仅局部亮度归一化',a.ARMS[1]:'仅涡旋合成语义监督',a.ARMS[2]:'亮度归一化＋涡旋合成监督'}

def record():
    r=a.ROOT;a.torch.set_num_threads(4)
    acceptance=a.read(r/'review/screen_numeric_audit.json');assert acceptance['status']=='PASS'
    a.verify(acceptance['audit_source']);a.verify(acceptance['summary']);a.verify(acceptance['durable_supervisor_exit'])
    decision=a.read(r/'review/screen_decision.json');assert decision['status']=='NOT_QUALIFIED_STOP'
    a.verify(decision['audit']);a.verify(decision['summary']);binding=a.verify_binding()
    rows=a.read(r/'results/screen/oof_records.json')['records'];assert len(rows)==156
    real_metrics=acceptance['recalculated_seed_metrics']
    by_arm={arm:{row['id']:row for row in rows if row['arm']==arm} for arm in (a.CONTROL,)+a.ARMS}
    missed={};gtkeys=set();transitions=[];paired=[]
    for arm,records in by_arm.items():
        assert len(records)==39
        missed[arm]=set()
        for image_id,row in records.items():
            measured=a.match(row['predictions_native'],row['ground_truth_boxes_native'])
            for gi in range(len(row['ground_truth_boxes_native'])):
                key=(image_id,gi);gtkeys.add(key)
                if gi in measured['fn_gt_indices']:missed[arm].add(key)
    assert len(gtkeys)==45
    for arm in a.ARMS:
        recovered=sorted(missed[a.CONTROL]-missed[arm]);newly_missed=sorted(missed[arm]-missed[a.CONTROL]);persistent=sorted(missed[arm]&missed[a.CONTROL])
        paired.append(dict(arm=arm,label=LABELS[arm],recovered_control_misses=len(recovered),new_misses_of_control_detections=len(newly_missed),
            shared_misses=len(persistent),recovered_GT=[dict(id=k[0],gt_index=k[1]) for k in recovered],
            newly_missed_GT=[dict(id=k[0],gt_index=k[1]) for k in newly_missed],
            scope='Post hoc per-provided-GT transition at the fixed threshold/IoU; not expert truth adjudication or selection.'))
    for key in sorted(gtkeys):
        row=dict(id=key[0],gt_index=key[1],GT=by_arm[a.CONTROL][key[0]]['ground_truth_boxes_native'][key[1]])
        for arm in by_arm:row[arm+'_missed']=key in missed[arm]
        transitions.append(row)
    synth=a.read(r/'results/screen/synthetic_diagnostic.json');synthetic_pooled=[]
    for arm in (a.CONTROL,)+a.ARMS:
        parts=[x for x in synth['summary'] if x['arm']==arm];assert len(parts)==2
        pp=a.pool(parts)
        negative_images=sum(x['negative_images'] for x in parts)
        negative_fp=sum(x['negative_fp_per_image']*x['negative_images'] for x in parts)
        synthetic_pooled.append(dict(arm=arm,label=LABELS[arm],**pp,negative_images=negative_images,negative_fp_per_image=negative_fp/negative_images,
            negative_recall=None,negative_f1=None,unique_generator_groups=32,
            dependence='Same32groups in dim/bright views repeated across3fold finals. Counts are dependent; not384 independent events or real aurora F1.'))
    a.csvfile(r/'review/screen_GT_transitions.csv',transitions)
    a.csvfile(r/'review/screen_paired_miss_changes.csv',paired)
    a.csvfile(r/'review/screen_procedural_pooled_metrics.csv',synthetic_pooled)
    value=dict(created_utc=a.utc_now(),analysis_type='Post hoc descriptive; no model/threshold/weight selection or new inference',
        source_binding_sha256=binding,real_seed_metrics=real_metrics,paired_miss_changes=paired,procedural_pooled_metrics=synthetic_pooled,
        fixed_protocol=a.entry(r/'protocol.json'),numeric_audit=a.entry(r/'review/screen_numeric_audit.json'),
        actual_optimizer_executions=acceptance['actual_total_optimizer_executions'],model_inference_calls=0,optimizer_updates=0,
        original_labels_changed=False,new_real_negative_labels=False,source=a.entry(Path(__file__)))
    a.immutable(r/'review/screen_interpretation.json',value)
    a.immutable(r/'review/posthoc_source_binding.json',dict(analysis_source=a.entry(Path(__file__)),training_binding_sha256=binding,
        audit=a.entry(r/'review/screen_numeric_audit.json'),interpretation=a.entry(r/'review/screen_interpretation.json')))
    lines=['# 首轮结果与解释','',
        '四组首轮、日期分组留出、共同源G1A0、微调seed26；固定score≥0.3及strict IoU>0.5。39图45框、28日期组为反复开发的历史内部样本。',
        '9个新模型各600步，总实际5400次优化，无恢复重放。旧三个448对照直接复用。所有新final锁定后才统一推理；进程exit0。','',
        '|方案|TP|计分FP|FN|F1|','|---|---:|---:|---:|---:|']
    for m in real_metrics:lines.append(f"|{LABELS[m['arm']]}|{m['tp']}|{m['fp']}|{m['fn']}|{100*m['f1']:.2f}%|")
    lines += ['',
        '结论：当前固定LCN使表现下降；单独程序语义监督在主指标上持平；联合方案下降，未达确认门槛。按预注册停止，不补seed42/2026，不用其他消融替代联合候选，不搜索阈值/权重。',
        '这不是证明所有亮度归一化都无效，而是当前实现/参数与适配预算没有带来改善。','',
        '## 合成任务与真实迁移的差距','',
        '|方案|程序诊断TP/FP/FN|程序诊断F1|程序负图FP/image|','|---|---|---:|---:|']
    for m in synthetic_pooled:lines.append(f"|{LABELS[m['arm']]}|{m['tp']}/{m['fp']}/{m['fn']}|{100*m['f1']:.2f}%|{m['negative_fp_per_image']:.4f}|")
    lines += ['',
        '程序诊断是相同生成器家族的32个留出组，每组明暗两视图、三折final重复观察。上述计数有依赖，不代表独立自然样本；纯负图recall/F1为null。',
        '语义监督在程序诊断约99%，但真实F1没有提高，说明本轮确实优化了程序任务，却尚未获得真实定位收益。合成外观/几何定义/尺度与真实极光的差距，以及适配方式，是后续需要区分验证的因素；当前结果不能确定哪个是唯一原因。',
        'LCN的平坦噪声预检标准差约放大5.47倍，且改变输入分布。它可能削弱有用亮度信息或放大噪声，但本轮没有独立因果检验，不能把这些猜测写成确定原因。','',
        '## 相同F1不代表漏检图片相同','',
        '|新组相对原对照|恢复的原漏框|新增漏框|共同漏框|','|---|---:|---:|---:|']
    for m in paired:lines.append(f"|{m['label']}|{m['recovered_control_misses']}|{m['new_misses_of_control_detections']}|{m['shared_misses']}|")
    lines += ['',
        '逐图/逐框身份和变化见screen_GT_transitions.csv、screen_paired_miss_changes.csv；固定主指标下的FN归因和计分FP分别见screen_missed_GT.csv及screen_scored_FP.csv。',
        '所有IoU0.1至0.9系列保留在results/screen/iou_metrics.csv。不能只挑某个更好IoU替代主指标。计分FP是未匹配提供框的预测，不能直接称专家确认的自然误检；原框集完整性的假设未解决。','',
        '## 复核与限制','',
        '同作者本地数值复核PASS：9final从绑定源严格完整重建、全state SHA；5400步顺序/aux/语义/整日期排除；156条真实缓存和1536条程序诊断预测用第二实现重解码与匹配；有限值、固定IoU、null、签名与事务核验。实际输入像素仅重建每run第1/200/400/600步，共36run-step，不冒称全像素重建。',
        '不是独立P2，不是新事件/新专家标注或部署负图验证；不能据单个微调seed声称稳定泛化或保证一区发表。',
        '按用户暂停额外图片生成的要求，本轮没有继续生成预测图库或报告图/PDF；没有新增报告PDF，故报告字体审计不适用，不能伪称已做。训练前2张输入QC共32帧曾实际打开并受签，这不等于真实结果可视验收。',
        '冻结训练绑定、原数据与旧实验均未改动；负结果、拒绝的未绑定v2及其预检、全部代码参数/日志/权重/缓存/源CSV均保留。','']
    report=r/'review/首轮结果与解释.md';report.write_text('\n'.join(lines),encoding='utf-8')
    w=a.read(r/'review/work_status.json');w.update(state='local_screen_complete_pending_independent_review_no_confirmation',
        updated_utc=a.utc_now(),new_training_allowed=False,decision=a.entry(r/'review/screen_decision.json'),interpretation=a.entry(report),
        local_numeric_audit=a.entry(r/'review/screen_numeric_audit.json'),independent_P2=False,whole_project_final=False)
    a.atomic_json(r/'review/work_status.json',w)
    print(json.dumps(dict(real_metrics=real_metrics,paired_miss_changes=paired,procedural_metrics=synthetic_pooled,decision=decision['status'],report=a.entry(report)),ensure_ascii=False))

if __name__=='__main__':record()
