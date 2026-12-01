"""Finish CPU receipt after saved actual-view records; retain prior path-error source."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'CAM'
REV = RUN / 'review'
OUT = REV / 'delivery'


def load(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()


def write(p, v):
    with p.open('x', encoding='utf-8') as f: json.dump(v, f, ensure_ascii=False, indent=2)


def main():
    time = datetime.now().astimezone().isoformat()
    assert not (REV / 'completion_receipt.json').exists()
    exits = {n: load(REV / (n + '.json')) for n in ['worker_exit', 'worker_process_exit', 'audit_exit', 'supervisor_exit', 'train_wrapper_exit']}
    assert all(v['exit_code'] == 0 for v in exits.values())
    audit = load(REV / 'integrity_audit.json'); assert audit['status'] == 'PASS'
    visual = load(REV / 'technical_visual_acceptance.json')
    assert visual['status'] == 'PASS_FOR_TECHNICAL_DISPLAY_ONLY'
    assert visual['images_actually_viewed'] == 4 and visual['panels_actually_viewed'] == 8
    for case in visual['cases']:
        assert case['actual_observation'] and sha(case['panel_path']) == case['panel_sha256']
        assert case['technical_display_correspondence'] == 'PASS'
    curve = load(REV / 'curve_visual_acceptance.json')
    for item in curve['viewed_images']: assert sha(item['path']) == item['sha256']
    final_report = OUT / 'CAM_最终交付报告.md'; assert final_report.exists()
    history = ROOT / 'review/delivery_prepare_history/01_receipt_path_error'
    assert sha(history / 'record_CAM_delivery_acceptance.py') == load(history / 'error.json')['source_sha256']
    files = [p for p in OUT.rglob('*') if p.is_file()]
    files += [REV / 'technical_visual_acceptance.json', REV / 'curve_visual_acceptance.json', REV / 'integrity_audit.json',
              ROOT / 'review/record_CAM_delivery_acceptance.py', Path(__file__), history / 'error.json']
    manifest = REV / 'delivery_manifest.json'
    write(manifest, {'time': time, 'files': [{'path': p.relative_to(RUN).as_posix() if p.is_relative_to(RUN) else str(p),
          'sha256': sha(p), 'bytes': p.stat().st_size} for p in sorted(files)],
          'previous_path_error_preserved': str(history), 'additional_optimizer_updates': 0, 'additional_model_forwards': 0,
          'semantic_correctness': 'user_manual_pending'})
    freeze = load(REV / 'freeze_receipt.json'); summary = load(RUN / 'results/summary.json')
    write(REV / 'completion_receipt.json', {'completed_at': time,
        'state': 'TECHNICAL_DELIVERY_COMPLETE_MANUAL_CORRECTNESS_PENDING', 'method': 'CAM',
        'binding_sha256': freeze['binding_sha256'], 'binding_items': freeze['items'], 'protocol_sha256': freeze['protocol_sha256'],
        'epochs': 100, 'batch_starts': audit['batch_starts'], 'batch_completions': audit['batch_completions'],
        'actual_optimizer_updates': summary['actual_optimizer_updates'], 'AMP_skips': summary['AMP_skips'],
        'preflight_updates_discarded': 3, 'preflight_AMP_skips': 0, 'synthetic_restore_replay_updates_included_in_preflight3': 1,
        'real_preflight_optimizer_updates': 0, 'real_preflight_forward_images': 8,
        'additional_delivery_optimizer_updates': 0, 'additional_delivery_model_forwards': 0, 'exits': exits,
        'integrity_audit': 'PASS', 'audit_scope': 'same-author local integrity verification',
        'technical_visual_acceptance': {'images': 4, 'panels': 8, 'record_sha256': sha(REV / 'technical_visual_acceptance.json')},
        'curve_visual_acceptance_sha256': sha(REV / 'curve_visual_acceptance.json'),
        'coordinate_rows_including_empty': 80, 'coordinate_groups': 78,
        'results_summary': summary, 'output_inventory': load(OUT / 'output_inventory.json'),
        'independent_validation': False, 'automatic_localization_F1': False, 'semantic_correctness': 'user_manual_pending',
        'raw_summary_and_pending_checklist_are_historical_stage_records': True,
        'report': final_report.relative_to(RUN).as_posix(), 'gallery': 'review/delivery/gallery.html',
        'delivery_manifest_sha256': sha(manifest), 'delivery_path_error_history': str(history),
        'directory_bytes': sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file()),
        'free_disk_bytes': shutil.disk_usage(ROOT).free, 'next_authorized_method': 'BCAM'})
    for p in [REV / 'milestones.json', ROOT / 'review/milestones.json']:
        v = load(p); v.update(CAM_technical_delivery_reported=True, last_report_time=time)
        if p.parent == REV: v['delivery_reported'] = True
        p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    p = ROOT / 'review/work_status.json'; v = load(p)
    v.update(time=time, state='CAM_DELIVERED_BCAM_GPU_PREFLIGHT_NEXT', methods_completed=['PSAM_readout_reuse', 'CAM'],
             current_method='BCAM', next_method_GPU_preflight_authorized=True)
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'CAM_technical_delivery': 'COMPLETE', 'report': str(final_report), 'next_method': 'BCAM'}, ensure_ascii=False))


if __name__ == '__main__': main()
