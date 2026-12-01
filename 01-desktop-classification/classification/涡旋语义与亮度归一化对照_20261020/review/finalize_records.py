"""Archive a completed, unsuccessful bounded screen; never resume or modify training."""
import sys,csv,json
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).absolute().parent))
import audit_phase as a

def finalize():
    a.torch.set_num_threads(4);root=a.ROOT
    audit=a.read(root/'review/screen_numeric_audit.json');assert audit['status']=='PASS'
    decision=a.read(root/'review/screen_decision.json');assert decision['status']=='NOT_QUALIFIED_STOP'
    a.verify(decision['audit']);a.verify(decision['summary']);a.verify(audit['audit_source']);a.verify(audit['durable_supervisor_exit'])
    post=a.read(root/'review/posthoc_source_binding.json')
    for key in ('analysis_source','audit','interpretation'):a.verify(post[key])
    raw=a.read(root/'results/screen/oof_records.json')['records'];misses=[];fps=[]
    for r in raw:
        counts=a.match(r['predictions_native'],r['ground_truth_boxes_native'])
        common=dict(arm=r['arm'],seed=r['seed'],fold=r['fold'],id=r['id'],image_name=Path(r['image_path']).name,
            image_path=r['image_path'],image_sha256=r['image_sha256'],date_group=r['group_id'])
        assert Path(r['image_path']).is_file() and a.sha(r['image_path'])==r['image_sha256']
        for gi in counts['fn_gt_indices']:
            misses.append(dict(common,gt_index=gi,GT_native=r['ground_truth_boxes_native'][gi],
                note='Missed provided GT at fixed score0.3/strictIoU0.5; not necessarily absent visual proposal.'))
        for pi in counts['fp_prediction_indices']:
            fps.append(dict(common,prediction_index=pi,prediction_native=r['predictions_native'][pi],
                note='Unmatched to supplied GT, not expert-confirmed natural false target.'))
    assert len(misses)==61 and len(fps)==39
    a.csvfile(root/'review/screen_missed_image_index.csv',misses)
    a.csvfile(root/'review/screen_scored_FP_image_index.csv',fps)
    for name,count in (('screen_missed_image_index.csv',61),('screen_scored_FP_image_index.csv',39)):
        with (root/'review'/name).open(encoding='utf-8-sig',newline='') as f:assert len(list(csv.DictReader(f)))==count
    note=root/'review/漏检与误检索引说明.md'
    note.write_text('''# 逐图索引

screen_missed_image_index.csv含四组共61条漏框记录，screen_scored_FP_image_index.csv含四组共39条计分FP记录。每条含原始文件名、绝对路径、日期组、fold、seed、框坐标与源SHA；重复同图/同框跨版本计数，不能当61张/39张不同图片。

screen_GT_transitions.csv给出45个提供GT框在四组间的检出变化。单独语义监督仍漏同样13个提供框；LCN找回2个但新增7个漏框；联合找回4个但新增8个漏框。

这些索引只读取已经固定的OOF预测，不重新推理、不画图库、不改GT，也不把未匹配预测或未审候选当负例。源预测和不同IoU系列保留在results/screen。
''',encoding='utf-8')
    a.require_space()
    # Mutable operational status/notification journals are explicitly outside the content snapshot.
    manifest=root/'results/复现清单.json';acceptance=root/'review/local_screen_acceptance.json';checksum=root/'review/local_screen_acceptance.sha256'
    excluded={manifest,acceptance,checksum,root/'review/work_status.json',root/'review/milestones.json',root/'review/user_status_updates.jsonl'}
    files=[a.entry(p) for p in sorted(root.rglob('*'),key=str) if p.is_file() and p not in excluded]
    binding=a.read(root/'results/binding.json')
    a.immutable(manifest,dict(created_utc=a.utc_now(),root=str(root),training_binding=a.entry(root/'results/binding.json'),
        files=files,external_frozen_dependencies=binding['payload']['dependencies'],
        excluded_mutable_operational_files=[str(p.relative_to(root)) for p in sorted(excluded,key=str)],
        commands=dict(screen='D:\\CodexEnvs\\classification\\python.exe -B code/supervise.py --phase screen',
            resume='Only if failed and exited, same binding: code/supervise.py --phase screen --resume',
            audit='D:\\CodexEnvs\\classification\\python.exe -B review/audit_phase.py screen'),
        should_relaunch=False,confirmation_allowed=False,actual_new_models=9,actual_formal_optimizer_updates=5400,
        actual_preflight_synthetic_updates=6,actual_preflight_real_updates=0,
        actual_new_real_OOF_records=117,external_control_OOF_records_reused=39,
        actual_procedural_diagnostic_predictions=1536,procedural_unique_diagnostic_groups=32,
        screen_unique_train_semantic_groups_used=600,screen_unique_train_semantic_frames_used=2400,
        additional_semantic_presentations=14400,real_presentations=21600,
        report_figures_generated=False,report_PDF_font_audit='not_applicable_no_report_PDF',
        accepted_input_QC_frames_actually_opened=32,rejected_v2_QC_frames_actually_opened=32,
        scope=a.SCOPE,whole_project_final=False,independent_P2=False))
    for f in files:a.verify(f)
    v=dict(status='LOCAL_SCREEN_COMPLETE_PENDING_INDEPENDENT_REVIEW_NO_CONFIRMATION',completed_utc=a.utc_now(),
        training_binding=a.entry(root/'results/binding.json'),numeric_audit=a.entry(root/'review/screen_numeric_audit.json'),
        decision=a.entry(root/'review/screen_decision.json'),report=a.entry(root/'review/首轮结果与解释.md'),
        reproduction_manifest=a.entry(manifest),finalizer_source=a.entry(Path(__file__)),
        real_seed_metrics=audit['recalculated_seed_metrics'],missed_GT_index_rows=len(misses),scored_FP_index_rows=len(fps),
        new_models=9,actual_optimizer_executions=5400,all_training_processes_exited=True,
        source_and_original_data_unchanged=True,independent_P2=False,whole_project_final=False,
        no_confirmation_or_third_round=True,no_new_gallery_or_paper_figures=True,
        no_report_PDF_font_check_claim=True,content_snapshot_files_verified=len(files),scope=a.SCOPE)
    a.immutable(acceptance,v)
    checksum.write_text(a.sha(acceptance)+'  local_screen_acceptance.json\n',encoding='ascii')
    w=a.read(root/'review/work_status.json');w.update(state=v['status'],updated_utc=a.utc_now(),local_acceptance=a.entry(acceptance),
        reproduction_manifest=a.entry(manifest),new_training_allowed=False,whole_project_final=False,independent_P2=False)
    a.atomic_json(root/'review/work_status.json',w)
    print(json.dumps(dict(status=v['status'],manifest_files=len(files),acceptance=a.entry(acceptance),manifest=a.entry(manifest)),ensure_ascii=False))
if __name__=='__main__':finalize()
