"""Honor the user's stop at the previously reported 220 images, preserving all prior work."""
from __future__ import annotations
import hashlib
import json
import math
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(__file__).resolve().parents[1]
SCOPE = ROOT/'scope_220'
NAMES = ['A_001_020.json','B_082_101.json','B_102_121.json','B_122_141.json','B_142_161.json',
         'C_162_181.json','C_182_201.json','C_202_221.json',
         'D_242_261.json','D_262_281.json','D_282_301.json']


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_new(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def main():
    full_manifest = json.loads((ROOT/'data/manifest.json').read_text(encoding='utf-8-sig'))
    source = {r['id']:r for r in full_manifest['records']}
    records, proposals, source_files = [], [], []
    seen = set()
    for name in NAMES:
        path = ROOT/'proposals'/name
        batch = json.loads(path.read_text(encoding='utf-8-sig'))
        source_files.append({'path':str(path),'sha256':sha(path),'records':len(batch['records'])})
        for candidate in batch['records']:
            image_id = candidate['image_id']
            assert image_id not in seen, image_id
            seen.add(image_id)
            original = source[image_id]
            assert candidate['source_sha256'] == original['sha256']
            assert sha(Path(original['image_path'])) == original['sha256']
            assert candidate.get('full_image_complete_approved',False) is False
            assert candidate.get('user_review_status','pending') == 'pending'
            for box in candidate['boxes']:
                x1,y1,x2,y2 = box['xyxy']
                assert all(isinstance(v,(int,float)) and math.isfinite(v) for v in [x1,y1,x2,y2])
                assert 0 <= x1 < x2 <= original['width'] and 0 <= y1 < y2 <= original['height'], image_id
            records.append(dict(original))
            proposals.append({**candidate,'original_proposal_file':name,'original_index':original['index']})
    assert len(records) == len(seen) == 220
    pairs = sorted(zip(records,proposals),key=lambda pair:pair[0]['index'])
    records,proposals = [],[]
    for index,(record,proposal) in enumerate(pairs,1):
        record['original_index'] = record['index']
        record['index'] = index
        proposal['index'] = index
        records.append(record);proposals.append(proposal)
    manifest = {**full_manifest,'schema':'aurora_assisted_review_scope_220_v1','total':220,
                'user_scope':'user stopped remaining annotation; only the previously reported 220 images',
                'created_utc':datetime.now(timezone.utc).isoformat(),'records':records,
                'first_batch_indices':list(range(1,21)), 'parent_manifest_sha256':sha(ROOT/'data/manifest.json')}
    write_new(SCOPE/'data/manifest.json',manifest)
    write_new(SCOPE/'proposals/candidates_220.json',{'schema':'assistant_visual_proposals_v1',
        'user_review_status':'pending','full_image_complete_approved':False,'records':proposals,
        'lineage':source_files,'renumbering':'display index only; original index retained; judgments and boxes unchanged'})
    for name in ['index.html','app.js','styles.css','geometry.mjs']:
        target = SCOPE/'ui'/name
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as stream:
            stream.write((ROOT/'ui'/name).read_bytes())
    extra = sorted(p.name for p in (ROOT/'proposals').glob('*.json') if p.name not in NAMES)
    stats = {'scope_images':220,'proposed_boxes':sum(len(r['boxes']) for r in proposals),
             'status_counts':dict(Counter(r['status'] for r in proposals)),
             'human_approved_images':0,'source_image_SHA_matches':220,'coordinate_checks':'PASS',
             'remaining_annotation_cancelled_by_user':True,'additional_files_preserved_but_excluded':extra,
             'formal_localization_F1_computed':False,'training_resumed':False}
    write_new(SCOPE/'scope_receipt.json',{'created_utc':datetime.now(timezone.utc).isoformat(),
        'user_instruction':'这220张照片够了嘛？可以不对剩下地照片进行标记',
        'scope':stats,'selected_source_files':source_files,
        'manifest_sha256':sha(SCOPE/'data/manifest.json'),
        'proposal_sha256':sha(SCOPE/'proposals/candidates_220.json'),
        'original_321_manifest_preserved':True,'source_images_modified':False})
    print(json.dumps(stats,ensure_ascii=False))


if __name__ == '__main__':
    main()
