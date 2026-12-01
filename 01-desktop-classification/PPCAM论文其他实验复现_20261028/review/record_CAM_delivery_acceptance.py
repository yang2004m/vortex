"""Record manually authored observations AFTER actual image-tool viewing, CPU only."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'CAM'
REV = RUN / 'review'
OUT = REV / 'delivery'


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write(p, obj):
    with Path(p).open('x', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def main():
    time = datetime.now().astimezone().isoformat()
    exits = {name: load(REV / (name + '.json')) for name in
             ['worker_exit', 'worker_process_exit', 'audit_exit', 'supervisor_exit', 'train_wrapper_exit']}
    assert all(v['exit_code'] == 0 for v in exits.values())
    audit = load(REV / 'integrity_audit.json')
    assert audit['status'] == 'PASS'
    pending = load(OUT / 'visual_checklist_pending.json')
    predictions = load(RUN / 'results/maps_final/predictions.json')
    by_id = {p['source_id']: p for p in predictions}
    # These observations were authored by the assistant after four actual view_image results.
    observations = {
        'L039': 'A thin bright band crosses the upper-middle image and is brightest toward the right. The CAM overlay is broadly red across the frame, with one green rectangle touching all four image edges. Saved xyxy [0,0,440,440] corresponds to that displayed rectangle.',
        'L019': 'A wavy bright band crosses the middle and several fainter bands lie below it. The CAM overlay spreads across most of the image, with one green frame-wide rectangle. Saved xyxy [0,0,440,440] matches the displayed extent.',
        'L026': 'A tall narrow bright structure runs diagonally from the lower-left toward the upper center. The CAM overlay is broad on the right. The single green rectangle leaves a narrow left margin and reaches the top, right and bottom edges; saved xyxy [33,0,440,440] matches this geometry.',
        'L004': 'A bright wavy band crosses the center and small saturated spots appear at the image boundary. The overlay is broadly red rather than confined to a compact patch. One green rectangle reaches the full image boundary, matching saved xyxy [0,0,440,440].',
    }
    cases = []
    for item in pending['cases']:
        case = by_id[item['source_id']]
        panel = Path(item['panel_path'])
        assert sha(panel) == item['panel_sha256']
        assert sha(case['image_path']) == item['source_sha256']
        assert len(case['maps']['CAM']['boxes_xyxy']) == 1
        cases.append({**item, 'actual_observation': observations[item['source_id']],
                      'saved_boxes_xyxy': case['maps']['CAM']['boxes_xyxy'],
                      'technical_display_correspondence': 'PASS', 'expert_semantic_judgment': 'not performed'})
    visual = {'recorded_at': time, 'status': 'PASS_FOR_TECHNICAL_DISPLAY_ONLY',
        'method': 'Actual functions.view_image inspection of four final100 original+CAM image plates in this turn; this script only saves previously authored observations',
        'images_actually_viewed': 4, 'panels_actually_viewed': 8, 'checkpoint': 'final100',
        'checkpoint_sha256': cases[0]['checkpoint_sha256'], 'preselection_sha256': pending['preselection_SHA'],
        'raw_predictions_sha256': sha(RUN / 'results/maps_final/predictions.json'),
        'numerical_audit_sha256': sha(REV / 'integrity_audit.json'), 'cases': cases,
        'full39_semantic_review_claimed': False, 'best_checkpoint_viewing_claimed': False,
        'semantic_correctness': 'user_manual_pending', 'automatic_localization_F1': False}
    write(REV / 'technical_visual_acceptance.json', visual)
    curve = {'recorded_at': time, 'status': 'PASS_FOR_DISPLAY_AND_SOURCE_CORRESPONDENCE',
        'method': 'Actual functions.view_image inspection of color and grayscale learning_curves images',
        'source_CSV_sha256': sha(RUN / 'results/learning_curve.csv'),
        'viewed_images': [{'path': str(OUT / n), 'sha256': sha(OUT / n)}
                          for n in ['learning_curves.png', 'learning_curves_grayscale.png']],
        'observations': [
            'Both panels show all100 epochs. Primary loss declines steeply early and more slowly later; validation loss has visible intermediate spikes. No data smoothing or missing epochs is claimed.',
            'The accuracy panel uses a 0-to100 percent axis. Both lines approach the upper end; final and selected values are reported separately in the table rather than read as identical.',
            'Blue solid and orange dashed series are distinguishable; grayscale remains distinguishable by line style. English labels, axes and titles are readable without cropped text or missing glyphs.',
            'The dotted vertical line marks the validation-selected epoch40. This meaning is explicitly added to the final report caption.',
            'Legends do not obscure the main data trend; panel labels align and no errors, uncertainty bands or multi-seed variance are invented.'
        ], 'programmatic_layout_issues': load(OUT / 'figure_layout_check.json')['programmatic'],
        'actual_file_checks': {'learning_curves.png': 'PASS300dpi2160x990', 'learning_curves.svg': 'PASSvector',
                               'learning_curves_grayscale.png': 'PASS300dpi2160x990'},
        'check_command_first_attempt': 'Directory argument produced unsupported-extension WARN; files were then checked explicitly and passed. No plots or training were rerun.',
        'plot_build_note': 'Matplotlib could not write its external font cache; figure exports succeeded and were actually inspected.',
        'seed_replicates': 1, 'semantic_localization_accuracy_evaluated': False}
    write(REV / 'curve_visual_acceptance.json', curve)
    original_report = (OUT / '详细交付报告.md').read_text(encoding='utf-8')
    report = original_report.replace(
        '训练、导出及本地数值完整性核验已完成。实际技术读图和曲线读图仍须另记验收记录；本报告整理程序不能代替实际查看。',
        '训练、导出、本地数值完整性核验及预选4图共8面板的实际技术读图已完成。彩色／灰度学习曲线也已实际查看。定位语义正确性仍由用户核查；原始自动整理阶段报告与pending清单保留作为阶段来源。')
    report += '''

## 实际读图与结果解释补充

实际只查看final100的L039、L019、L026、L004四病例，共8面板；没有声称全39图语义审查或看过best40全部图。四病例各显示一个范围很大的框：L039、L019、L004均[0,0,440,440]，L026为[33,0,440,440]，与原始坐标及图像显示一致。该观察提示人工核查时应特别关注空间集中程度；它不等于按人工框自动判对错。不能由高分类正确率推断定位已经准确。

训练CE从首轮0.652761降至最终0.008876，验证逐批加权CE从0.600610降至0.017606。验证分类选择在第40轮598/603，最终第100轮596/603，减少2张（约0.332个百分点）；同时CE从第40轮0.029003继续降至0.017606。两项衡量不同方面，必须同时保留。右侧准确率曲线中的灰色竖点线表示第40轮选择位置。单种子及训练父图派生验证的设定不能支持独立泛化或统计显著性结论。

本轮新增预检合成成功优化3次，其中1次为明确合成恢复重放；预检AMP跳步0、真实预检优化0、真实前向8图。正式68374次优化与26次跳步单列。交付整理、独立连通区域核对与读图新增优化0、模型前向0。完整核验PASS只说明记录和数值一致，不代表准确性由专家验收。

验收记录位于上级technical_visual_acceptance.json与curve_visual_acceptance.json；完成状态以completion_receipt.json为准。图册默认最终100轮，另可切换验证选择的40轮；每种权重各39图，均保留40个框、0空输出，这些仅为产物数量。
'''
    final_report = OUT / 'CAM_最终交付报告.md'
    with final_report.open('x', encoding='utf-8') as f:
        f.write(report)
    manifest_files = [p for p in OUT.rglob('*') if p.is_file()]
    manifest_files += [REV / 'technical_visual_acceptance.json', REV / 'curve_visual_acceptance.json',
                      REV / 'integrity_audit.json', Path(__file__)]
    manifest = REV / 'delivery_manifest.json'
    write(manifest, {'time': time, 'files': [{'path': p.relative_to(RUN).as_posix(), 'sha256': sha(p),
          'bytes': p.stat().st_size} for p in sorted(manifest_files)], 'added_optimizer_updates': 0,
          'added_model_forwards': 0, 'semantic_correctness': 'user_manual_pending'})
    summary = load(RUN / 'results/summary.json')
    freeze = load(REV / 'freeze_receipt.json')
    inventory = load(OUT / 'output_inventory.json')
    write(REV / 'completion_receipt.json', {'completed_at': time,
        'state': 'TECHNICAL_DELIVERY_COMPLETE_MANUAL_CORRECTNESS_PENDING', 'method': 'CAM',
        'binding_sha256': freeze['binding_sha256'], 'binding_items': freeze['items'],
        'protocol_sha256': freeze['protocol_sha256'], 'epochs': 100, 'batch_starts': 68400, 'batch_completions': 68400,
        'actual_optimizer_updates': 68374, 'AMP_skips': 26, 'preflight_updates_discarded': 3,
        'preflight_AMP_skips': 0, 'synthetic_restore_replay_updates_included_in_preflight3': 1,
        'real_preflight_optimizer_updates': 0, 'real_preflight_forward_images': 8,
        'additional_delivery_optimizer_updates': 0, 'additional_delivery_model_forwards': 0,
        'exits': exits, 'integrity_audit': 'PASS', 'audit_scope': 'same-author local integrity verification',
        'technical_visual_acceptance': {'images': 4, 'panels': 8, 'record_sha256': sha(REV / 'technical_visual_acceptance.json')},
        'curve_visual_acceptance_sha256': sha(REV / 'curve_visual_acceptance.json'),
        'coordinate_rows_including_empty': 80, 'coordinate_groups': 78, 'results_summary': summary,
        'output_inventory': inventory, 'independent_validation': False, 'automatic_localization_F1': False,
        'raw_summary_and_pending_checklist_are_historical_stage_records': True,
        'semantic_correctness': 'user_manual_pending', 'report': final_report.relative_to(RUN).as_posix(),
        'gallery': 'review/delivery/gallery.html', 'delivery_manifest_sha256': sha(manifest),
        'directory_bytes': sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()),
        'free_disk_bytes': shutil.disk_usage(ROOT).free, 'next_authorized_method': 'BCAM'})
    for p in [REV / 'milestones.json', ROOT / 'review/milestones.json']:
        value = load(p)
        value.update(CAM_technical_delivery_reported=True, last_report_time=time)
        if p.parent == REV:
            value.update(delivery_reported=True)
        p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    state = load(ROOT / 'review/work_status.json')
    state.update(time=time, state='CAM_DELIVERED_BCAM_GPU_PREFLIGHT_NEXT',
                 methods_completed=['PSAM_readout_reuse', 'CAM'], current_method='BCAM',
                 next_method_GPU_preflight_authorized=True)
    (ROOT / 'review/work_status.json').write_text(json.dumps(state, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'CAM_technical_delivery': 'COMPLETE', 'report': str(final_report),
                      'images_actually_viewed': 4, 'panels': 8, 'next_method': 'BCAM'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
