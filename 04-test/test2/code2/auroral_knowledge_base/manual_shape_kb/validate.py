"""Verify coverage, saved annotation hashes, crops and generated image cards."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from PIL import Image
from morphology_taxonomy import TYPES,VERSION

HERE=Path(__file__).resolve().parent


def read_rows(name):
    return [json.loads(line) for line in (HERE/name).read_text(encoding='utf8').splitlines() if line.strip()]


def check_frame(record):
    annotation=HERE/record['annotation']
    raw=annotation.read_bytes()
    assert sha256(raw).hexdigest()==record['annotation_sha256'],annotation
    data=json.loads(raw)
    assert bool(data['regions'])==record['user_is_vortex'],annotation
    assert len(data['regions'])==record['region_count'],annotation
    original=HERE/record['original']
    assert sha256(original.read_bytes()).hexdigest()==record['source_sha256'],original
    with Image.open(original) as image:
        assert list(image.size)==record['size'],original
    return (record['filename'],record['region_count'])


def check_region(record):
    assert record['user_label']=='auroral_vortex',record['case_id']
    assert record['type_code'] in TYPES,record['case_id']
    assert record['type_name']==TYPES[record['type_code']]
    assert record['taxonomy_version']==VERSION
    assert len(record['shape_tags'])>=8
    assert len(record['retrieval_labels'])==len(set(record['retrieval_labels']))
    assert record['retrieval_labels']==[t['code'] for t in record['shape_tags']]
    assert 'shape:'+record['type_code'] in record['retrieval_labels']
    assert len(record['evidence_zh'])>=30,record['case_id']
    assert isinstance(record['needs_review'],bool)
    assert isinstance(record['winding_evidence_needs_review'],bool)
    crop=HERE/record['crop']
    assert sha256(crop.read_bytes()).hexdigest()==record['crop_sha256'],crop
    with Image.open(HERE/record['original']) as original,Image.open(crop) as cut:
        expected=original.crop(tuple(record['box']))
        assert expected.size==cut.size and expected.mode==cut.mode and expected.tobytes()==cut.tobytes(),crop
        assert list(original.size)==record['source_size']
        assert cut.size==(record['features']['width'],record['features']['height'])
        x,y,r,b=record['context_box'];a,c,d,e=record['box']
        assert 0<=x<=a<d<=r<=original.width and 0<=y<=c<e<=b<=original.height
    card=(HERE/record['annotated_card']).resolve()
    assert card.is_relative_to((HERE/'cards_v2').resolve()),card
    assert card.parent.name==record['type_code'],card
    with Image.open(card) as image:
        assert image.format=='PNG' and image.width==960 and image.height>=680,card
        image.verify()
    return record['case_id']


def main():
    frames=read_rows('frames.jsonl')
    records=read_rows('regions.jsonl')
    measured=read_rows('measurements.jsonl')
    stats=json.loads((HERE/'summary.json').read_text(encoding='utf8'))
    assert len({r['filename'] for r in frames})==len(frames)
    assert len({r['case_id'] for r in records})==len(records)
    assert len({r['annotated_card'] for r in records})==len(records)
    assert len(measured)==len(records) and all(r.get('measurement_version')==2 for r in measured)
    assert len(frames)==stats['source_images']
    assert len(records)==stats['manual_regions']==stats['annotated_cards']
    assert sum(r['user_is_vortex'] for r in frames)==stats['user_positive_images']
    assert sum(not r['user_is_vortex'] for r in frames)==stats['user_negative_images']
    assert Counter(r['type_code'] for r in records)==Counter(stats['type_counts'])
    assert sum(r['needs_review'] for r in records)==stats['needs_review']
    assert sum(r['winding_evidence_needs_review'] for r in records)==stats['winding_connection_needs_review']
    assert Counter(r['filename'] for r in records)==Counter({r['filename']:r['region_count'] for r in frames if r['region_count']})
    frame_map={r['filename']:r for r in frames}
    for r in records:
        assert r['original']==frame_map[r['filename']]['original']
        assert r['annotation']==frame_map[r['filename']]['annotation']
    with ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(check_frame,frames))
        list(pool.map(check_region,records))
    assert len(list((HERE/'cards_v2').rglob('*.png')))==len(records)
    assert stats['taxonomy_version']==VERSION
    assert len(stats['type_counts'])==len(TYPES)==10
    assert stats['unique_retrieval_labels']==len({x for r in records for x in r['retrieval_labels']})
    indexed={r['case_id']:r for r in records}
    references=read_rows('morphology_references.jsonl')
    assert len(references)==stats['sampled_visual_reviews']
    for ref in references:
        row=indexed[ref['case_id']]
        assert ref['type_code']==row['type_code']
        assert ref['crop_sha256']==row['crop_sha256'] and ref['box']==row['box']
    m35=[r for r in records if 'N20040103G080653' in r['filename']]
    assert len(m35)==5 and all(r['type_code']=='F01' for r in m35)
    labels=read_rows('retrieval_labels.jsonl')
    assert len(labels)==len(records)
    for row,label in zip(records,labels):
        assert all(row[k]==v for k,v in label.items())
        assert len(row['similar_cases'])==6
        seen=set()
        for match in row['similar_cases']:
            other=indexed[match['case_id']]
            assert other['observation_key']!=row['observation_key']
            assert other['observation_key'] not in seen
            seen.add(other['observation_key'])
    from match_shapes import rank
    for options in ({},{'same_class':True},{'direction_sensitive':True}):
        matches=rank('M00035',top=6,**options)
        assert matches and all(r['observation_key']!=indexed['M00035']['observation_key'] for r in matches)
        assert all(matches[i]['score']>=matches[i+1]['score'] for i in range(len(matches)-1))
        if options.get('same_class'):assert all(r['type_code']=='F01' for r in matches)
    content=(HERE/'data.js').read_text(encoding='utf8')
    assert content.startswith('window.MANUAL_SHAPES=') and content.rstrip().endswith(';')
    offline=json.loads(content.split('=',1)[1].rstrip().rstrip(';'))
    assert offline['records']==records and offline['stats']==stats
    assert sha256(''.join(r['annotation_sha256'] for r in frames).encode()).hexdigest()==stats['snapshot_sha256']
    report=dict(status='passed',annotation_hashes_verified=len(frames),original_hashes_verified=len(frames),
                pixel_exact_crops=len(records),annotated_pngs_verified=len(records),
                unique_region_ids=len(records),described_and_classified=len(records),
                measurement_version=2,type_counts=stats['type_counts'],
                taxonomy_version=VERSION,reference_reviews_verified=len(references),
                multitag_records_verified=len(labels),unique_retrieval_labels=stats['unique_retrieval_labels'],
                M00035_regression='all_five_source_versions_F01',similarity_ranking='passed',
                source_snapshot_sha256=stats['snapshot_sha256'])
    (HERE/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,ensure_ascii=False))


if __name__=='__main__':
    main()
