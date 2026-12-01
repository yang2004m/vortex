"""Read-only original data inventory and explicit new adaptation subset."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from PIL import Image

ROOT = Path(os.path.abspath(__file__)).parents[1]
PROJECT = ROOT.parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda: f.read(2**20), b''):
            h.update(part)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_once(path, obj):
    path = Path(path)
    if path.exists():
        if read(path) != obj:
            raise RuntimeError('Refusing changed frozen manifest: '+str(path))
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def inspect(path):
    path = Path(os.path.abspath(path))
    payload = path.read_bytes()
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        width, height = image.size
    return {'path':str(path), 'bytes':len(payload), 'sha256':hashlib.sha256(payload).hexdigest(),
            'width':width, 'height':height}


def originals():
    original_root = PROJECT/'data'/'Aurora-tscam调整后'
    paths = sorted([p for split in ('train','val') for p in (original_root/split).rglob('*')
                    if p.is_file() and p.suffix.lower() in ('.jpg','.jpeg','.png')], key=str)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(inspect, paths))
    for row in rows:
        parts = Path(row['path']).relative_to(original_root).parts
        row['original_split'], row['original_image_label'] = parts[0], int(parts[1])
        row['spatial_label'] = None
    counts = {s:sum(r['original_split']==s for r in rows) for s in ('train','val')}
    assert counts == {'train':4380,'val':1095}, counts
    source = PROJECT/'空间形态方案对照_20261017'/'results'/'evaluation'/'input_manifest.json'
    prior = read(source)
    groups = {'positive':[], 'negative':[]}
    for record in prior:
        if record['group'] not in ('localization','strong_arc_negatives'):
            continue
        current = inspect(record['path'])
        assert current['sha256'] == record['sha256'] and current['bytes'] == record['bytes']
        current['id'] = record['id']
        current['boxes'] = record['boxes']
        if record['group']=='localization':
            assert current['boxes']
            current['group'] = 'positive'
            groups['positive'].append(current)
        else:
            assert current['boxes'] == []
            current['group'] = 'negative'
            current['negative_group'] = 'historical_AI_strong_arc_nonexpert'
            groups['negative'].append(current)
    assert len(groups['positive'])==39 and sum(len(x['boxes']) for x in groups['positive'])==45
    assert len(groups['negative'])==40
    excluded_diag = {r['sha256'] for rs in groups.values() for r in rs}
    val_sha = {r['sha256'] for r in rows if r['original_split']=='val'}
    included, excluded = [], []
    for record in rows:
        if record['original_split'] != 'train':
            continue
        reasons = []
        if record['sha256'] in excluded_diag:
            reasons.append('exact_diagnostic_content')
        if record['sha256'] in val_sha:
            reasons.append('exact_validation_content')
        if reasons:
            excluded.append({**record,'exclusion_reasons':reasons})
        else:
            included.append({**record,'domain':'aurora_unlabeled','boxes':None,
                             'label_semantics':'unlabeled; never negative objectness target'})
    assert included
    save_once(ROOT/'data'/'original_inventory.json', {'counts':counts,'records':rows,
        'originals_modified':False,'source_root':str(original_root)})
    save_once(ROOT/'data'/'diagnostic_manifest.json', {'source_manifest':str(source),
        'source_manifest_sha256':sha(source),'scope':'historical local diagnosis; no selection or training',
        'groups':groups})
    save_once(ROOT/'data'/'aurora_manifest.json', {'records':included,'excluded':excluded,
        'counts':{'original_train':4380,'included':len(included),'excluded':len(excluded)},
        'original_split_changed':False,
        'residual_risk':'Exact bytes only; reencoded duplicate, temporal neighbors and same events remain possible'})
    print(json.dumps({'status':'PASS','original_counts':counts,'adaptation':len(included),
                      'excluded':len(excluded),'diagnostic_images':39,'boxes':45,'negative_images':40}))


def external():
    asset = ROOT/'assets'/'asset_manifest.json'
    manifest = read(asset)
    records = []
    for row in manifest['external']['galaxy_zoo2']['images']:
        p = ROOT/'assets'/row['path']
        current = inspect(p)
        assert current['sha256']==row['sha256']
        records.append({**current,'domain':'galaxy_zoo2','boxes':None,'license':row['license'],
                        'source_url':row['source_url'],'label_semantics':'unlabeled convenience sample'})
    decoded = ROOT/'assets'/'typhoon_decode_manifest.json'
    if not decoded.exists():
        raise RuntimeError('Typhoon decoding pending; refusing to substitute another domain')
    dm = read(decoded)
    # The decode producer publishes a records list with derived image paths.
    drows = dm.get('records', dm.get('images', []))
    if not drows:
        raise RuntimeError('No decoded typhoon records')
    excluded = []
    for row in drows:
        p = Path(row.get('image_path',row.get('path','')))
        if not p.is_absolute():
            p = ROOT/p
        current = inspect(p)
        expected = row.get('image_sha256',row.get('sha256'))
        assert expected and current['sha256']==expected
        if row.get('training_eligible') is False:
            excluded.append({**current, 'domain':'digital_typhoon',
                             'quality_flags':row.get('quality_flags'),
                             'exclusion_reason':row.get('exclusion_reason',row.get('reason','producer quality flag'))})
            continue
        records.append({**current,'domain':'digital_typhoon','boxes':None,'license':'CC-BY-4.0',
                        'label_semantics':'unlabeled brightness-temperature image; no arm or vortex spatial truth'})
    assert len(records)==63 and sum(x['domain']=='galaxy_zoo2' for x in records)==32
    assert sum(x['domain']=='digital_typhoon' for x in records)==31 and len(excluded)==1
    save_once(ROOT/'data'/'external_manifest.json', {'records':records,'excluded':excluded,
        'source_sha256':{str(asset):sha(asset),str(decoded):sha(decoded)},
        'sampling':'32 convenience images acquired per domain;1typhoon source-quality artifact excluded before training;not representative corpus pretraining'})
    print(json.dumps({'status':'PASS','external_records':len(records)}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--original',action='store_true')
    parser.add_argument('--external',action='store_true')
    args=parser.parse_args()
    if not (args.original or args.external):
        parser.error('choose --original and/or --external')
    if args.original:
        originals()
    if args.external:
        external()
