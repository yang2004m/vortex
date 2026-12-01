"""Freeze a read-only 321-image scope, separating prior references from blind image assignments."""
from __future__ import annotations
import hashlib
import json
import sqlite3
import sys
from pathlib import Path
from datetime import datetime, timezone

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
DB = Path('D:/classification/双模型人工审核标注_20261024/state/annotations.sqlite3')
INDEX = Path('D:/classification/双模型人工审核标注_20261024/data/source_index.json')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write('\n')


def main():
    db_sha = sha(DB)
    connection = sqlite3.connect(DB.as_uri()+'?mode=ro&immutable=1', uri=True)
    connection.execute('PRAGMA query_only=ON')
    connection.row_factory = sqlite3.Row
    rows = connection.execute('SELECT r.* FROM current c JOIN revisions r ON c.image_id=r.image_id AND c.revision=r.revision').fetchall()
    statuses = {}
    for row in rows:
        statuses[row['status']] = statuses.get(row['status'],0)+1
    accepted = [row for row in rows if row['status'] in ('accepted','negative_confirmed')]
    if len(accepted) != 321:
        print(json.dumps({'statuses':statuses,'selected':len(accepted),'scope_not_written':True}, ensure_ascii=False))
        raise SystemExit('Expected the user-selected 321 accepted/negative_confirmed records; inspect status names before proceeding.')
    connection.close()
    index = {r['id']:r for r in json.loads(INDEX.read_text(encoding='utf-8-sig'))['records']}
    records, legacy = [], []
    for row in accepted:
        previous = json.loads(row['annotation_json'])
        item = index[row['image_id']]
        candidates = [Path(previous.get('clean_image_path','')), Path(item['path'])]
        original = next((p for p in candidates if p.is_file()), None)
        assert original is not None, row['image_id']
        expected = previous['image_sha256']
        assert sha(original) == expected, str(original)
        records.append({'id':row['image_id'],'filename':item['filename'], 'image_path':str(original),
                        'width':int(previous['width']),'height':int(previous['height']),
                        'sha256':expected,'dates':item.get('dates',[])})
        legacy.append({'image_id':row['image_id'],'revision':row['revision'],
                       'status':row['status'],'annotation':previous,
                       'current_completeness':'partial_or_unverified_per_user',
                       'not_approved_for_complete_GT':True})
    records.sort(key=lambda r:hashlib.sha256(('review_order_26:'+r['sha256']).encode()).hexdigest())
    for number, record in enumerate(records,start=1):
        record['index'] = number
    assert len({r['sha256'] for r in records}) == 321
    assert sha(DB) == db_sha
    manifest = {'schema':'aurora_assisted_review_scope_v1','created_utc':datetime.now(timezone.utc).isoformat(),
                'user_scope':'all 321 previously reviewed images; first 20 surfaced first',
                'coordinate_system':'original continuous pixel xyxy, top-left origin, no +1 area',
                'total':len(records),'first_batch_indices':list(range(1,21)),
                'prior_boxes_hidden_from_initial_visual_pass':True,'training_updates':0,'records':records}
    write_new(ROOT/'data/manifest.json', manifest)
    write_new(ROOT/'source_reference/legacy_annotations.json', {'schema':'read_only_reference_copy',
        'never_use_as_new_machine_visual_truth':True, 'records':legacy})
    shards = {'A':records[0:81], 'B':records[81:161], 'C':records[161:241], 'D':records[241:321]}
    for name, subset in shards.items():
        write_new(ROOT/f'assignments/{name}.json', {'schema':'blind_visual_assignment_v1','shard':name,'records':subset})
    write_new(ROOT/'source_reference/source_receipt.json', {'database':str(DB),'database_sha256':db_sha,
        'index':str(INDEX),'index_sha256':sha(INDEX),'old_status_counts':statuses,
        'selected_records':321,'unique_image_SHA':321,'all_images_SHA_match':True,
        'old_database_unchanged':True,'legacy_annotations_are_not_new_confirmations':True,
        'manifest_sha256':sha(ROOT/'data/manifest.json')})
    print(json.dumps({'selected':len(records),'legacy_statuses':statuses,'shards':{k:len(v) for k,v in shards.items()},
                      'first4':[{k:r[k] for k in ['index','id','filename','image_path']} for r in records[:4]]},ensure_ascii=False))


if __name__ == '__main__':
    main()
