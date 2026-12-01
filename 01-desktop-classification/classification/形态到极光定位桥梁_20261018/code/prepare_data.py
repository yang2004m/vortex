"""Create an outcome-independent, unlabelled review packet, preserving originals."""
from pathlib import Path
from collections import defaultdict, Counter
import csv
import re
import json
from bridge_common import ROOT, atomic_json, sha256, read_json, utc_now

def main():
    if (ROOT / 'data/annotations.json').exists():
        raise FileExistsError('Review packet exists: never overwrite human work')
    prior = ROOT.parent / '通用视觉与形态迁移_20261018'
    candidate_file = ROOT.parent / 'Claude/localization_150_v1/candidate_selection/manifests/all_candidate_pool.csv'
    inventory_path = prior / 'data/original_inventory.json'
    diagnostic_path = prior / 'data/diagnostic_manifest.json'
    inventory = read_json(inventory_path)['records']
    diagnostics = read_json(diagnostic_path)['groups']
    historical = [x for rows in diagnostics.values() for x in rows]
    pattern = re.compile(r'N(\d{8})G(\d{6})', re.I)
    excluded_dates = {pattern.search(Path(x['path']).name).group(1) for x in historical}
    excluded_hashes = {x['sha256'] for x in historical}
    by_name = defaultdict(list)
    for row in inventory:
        by_name[Path(row['path']).name].append(row)
    with candidate_file.open(encoding='utf-8-sig', newline='') as stream:
        old = list(csv.DictReader(stream))
    mapped, conflicts = [], []
    for row in old:
        matches = [x for x in by_name[row['filename']] if x['sha256'] == row['sha256']]
        if len(matches) != 1:
            raise RuntimeError('Cannot uniquely map old candidate: ' + row['filename'])
        current = matches[0]
        if sha256(current['path']) != row['sha256']:
            raise RuntimeError('Image bytes do not match candidate provenance')
        date = pattern.search(row['filename']).group(1)
        conflict = str(current['original_image_label']) != row['current_class_label']
        entry = {**current, 'id': 'B' + row['sha256'][:15], 'filename': row['filename'],
                 'date': date, 'group_id': 'DATE_' + date, 'old_candidate_id': row['candidate_id'],
                 'old_image_label': row['current_class_label'],
                 'old_image_label_source': str(candidate_file), 'image_label_conflict': conflict,
                 'label_semantics': 'image class is not a spatial annotation; hidden from annotator',
                 'spatial_annotation': None, 'historical_diagnostic_overlap': date in excluded_dates or row['sha256'] in excluded_hashes}
        mapped.append(entry)
        if conflict:
            conflicts.append(entry['id'])
    by_date = defaultdict(list)
    for row in mapped:
        if not row['historical_diagnostic_overlap']:
            by_date[row['date']].append(row)
    # Prefer class-1 candidates only to reduce annotation burden. These are NOT
    # vortex boxes; neither their class nor the held-out role is shown in the UI.
    chosen = [sorted(rows, key=lambda x: (x['original_image_label'] != 1, x['sha256']))[0]
              for rows in by_date.values()]
    chosen.sort(key=lambda x: sha256_text('bridge_packet_2026|' + x['date']))
    if len(chosen) < 48:
        raise RuntimeError('Insufficient nonhistorical dates for the fixed review packet')
    chosen = chosen[:48]
    for i, row in enumerate(chosen):
        row['partition'] = 'train' if i < 24 else ('dev' if i < 36 else 'test')
    chosen.sort(key=lambda x: sha256_text('blinded_review_order|' + x['id']))
    provenance = [{'filename': x['filename'], 'path': x['path'], 'sha256': x['sha256'],
                   'old_image_label': x['old_image_label'], 'old_image_label_source': str(candidate_file),
                   'current_image_label': x['original_image_label'], 'current_image_label_source': str(inventory_path),
                   'image_label_conflict': x['image_label_conflict'], 'spatial_annotation': None} for x in mapped]
    atomic_json(ROOT / 'data/candidate_inventory.json', {'schema_version': 1, 'records': provenance,
                'purpose': 'Provenance only; image class is not spatial truth'})
    protocol = {'schema_version': 1, 'purpose': 'Adapt the existing synthetic geometry detector to real auroral localization',
       'source_assets': str(prior / 'assets'),
       'arms': [{'name': 'box_pretrained', 'checkpoint': str(prior / 'results/training/screen/G0A0/seed_2026/final.pt'),
                 'sha256': 'e599f432048402d6bd7dc1c838d44e7ec59628cd4bba91fa4fb012d579f521e9'},
                {'name': 'geometry_pretrained', 'checkpoint': str(prior / 'results/training/screen/G1A0/seed_2026/final.pt'),
                 'sha256': '79e8d0e3460b8ca77fce9103a743bceb391b6456a19c8e4dde4eaae3f8115b6a'}],
       'source_choice': 'Controlled G0 versus G1 at A0, fixed before new labels; not selection on real F1. Neither arm used real-aurora A1 reconstruction.',
       'training': {'seed': 2026, 'steps': 600, 'effective_batch': 4, 'microbatch': 2,
                    'learning_rate': 0.0001, 'checkpoint_every': 100, 'encoder_frozen': True,
                    'primary_checkpoint': 'final600', 'new_real_curve_loss': False,
                    'augmentation': 'none in first bridge contrast; identical deterministic real-image sampling'},
       'inference': {'score_threshold': 0.3, 'nms_iou': 0.3, 'iou_threshold': 0.5,
                     'matching': 'maximum one-to-one cardinality then IoU; strict IoU>0.5'},
       'annotation': {'definition_version': 'local_vortex_v1', 'source': 'named human review only',
                      'coordinates': 'native continuous xyxy', 'whole_image_review_required': True,
                      'definition': 'Human-identified local auroral curling/winding structure. Full270degree spiral is NOT required. A bright or ordinary arc alone is not automatically a vortex. Mark uncertain if not identifiable; curves optional, not yet used for real geometric supervision.'},
       'readiness': {'minimum': {'train': {'reviewed': 8, 'positive_images': 4, 'date_groups': 8},
                                  'dev': {'reviewed': 4, 'positive_images': 2, 'date_groups': 4},
                                  'test': {'reviewed': 4, 'positive_images': 2, 'date_groups': 4}}},
       'evaluation': {'scope': 'internal date-group holdout; not external expert-defined new-event validation',
                      'test_only_after_both_finals_locked': True, 'select_weights_on_test': False,
                      'historical39_and40': 'excluded by exact hash AND complete date; never used as new supervision',
                      'original_split': 'untouched on disk; this is a separate spatial-annotation experiment'},
       'budget': {'arms': 2, 'optimizer_steps_total': 1200, 'automatic_search': False,
                  'next_round': 'requires analysis and a new versioned protocol; never optimize held-out test F1'}}
    atomic_json(ROOT / 'protocol.json', protocol)
    atomic_json(ROOT / 'data/candidates.json', {'schema_version': 1, 'created_utc': utc_now(), 'records': chosen,
                'selection': 'one image/date, deterministic hash ordering, image-class1 preferred; outcome-independent convenience packet'})
    atomic_json(ROOT / 'data/annotations.json', {'schema_version': 1, 'definition_version': 'local_vortex_v1',
                'records': [{'id': x['id'], 'image_sha256': x['sha256'], 'status': 'unreviewed', 'reviewed_by': '',
                             'human_confirmation': False, 'full_image_review': False, 'definition_version': 'local_vortex_v1',
                             'boxes': [], 'curves': [], 'notes': '', 'revision': 0} for x in chosen]})
    files = [inventory_path, diagnostic_path, candidate_file, prior / 'assets/teacher_asset_manifest.json',
             ROOT / 'protocol.json', ROOT / 'data/candidates.json', ROOT / 'data/candidate_inventory.json']
    files += list((ROOT / 'snapshots').glob('*.py'))
    teacher = read_json(prior / 'assets/teacher_asset_manifest.json')
    files += [prior / 'assets' / x['path'] for x in teacher['files']]
    files += [prior / 'assets' / teacher['weights']]
    files += [Path(a['checkpoint']) for a in protocol['arms']]
    for arm in protocol['arms']:
        if sha256(arm['checkpoint']) != arm['sha256']:
            raise RuntimeError('Pinned source checkpoint mismatch')
    atomic_json(ROOT / 'source_binding.json', {'schema_version': 1, 'created_utc': utc_now(),
                'files': [{'path': str(p), 'bytes': p.stat().st_size, 'sha256': sha256(p)} for p in sorted(set(files), key=str)]})
    summary = {'created_utc': utc_now(), 'old_candidates': len(old), 'mapped_sha_verified': len(mapped),
               'image_class_conflicts_preserved': len(conflicts), 'available_dates_after_exclusion': len(by_date),
               'historical_excluded_dates': sorted(excluded_dates), 'packet_images': len(chosen),
               'packet_date_groups': len({x['date'] for x in chosen}),
               'partitions': dict(Counter(x['partition'] for x in chosen)), 'new_human_spatial_annotations': 0,
               'physical_events_confirmed': False, 'original_data_or_split_modified': False}
    atomic_json(ROOT / 'review/data_preparation.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))

def sha256_text(s):
    import hashlib
    return hashlib.sha256(s.encode()).hexdigest()

if __name__ == '__main__':
    main()
