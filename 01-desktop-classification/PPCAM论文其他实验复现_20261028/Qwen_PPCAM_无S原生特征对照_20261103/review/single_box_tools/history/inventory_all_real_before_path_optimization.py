"""Inventory every file in recognized real-aurora datasets, retaining all versions/aliases."""
import concurrent.futures
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone, timedelta
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_original_ppcam import ROOT, OLD, BASE, read, write, sha, utc


def main():
    data = BASE.parent / 'classification/data'
    real = read(ROOT / 'data/real.json')
    roots = [data / n for n in ['Aurora', 'Aurora-tscam', 'Aurora-tscam调整后',
             'Aurora-Vortex-Classification-Dataset', '定位集150_v1', '实验需要的照片']]
    roots += sorted({Path(r['image']).parent for r in real['known_box_development']})
    roots += [OLD / 'data/validation_edited']
    ext = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
    files = []
    seen = set()
    for folder in roots:
        assert folder.is_dir(), str(folder)
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in ext:
                continue
            key = str(p.resolve()).casefold()
            if key in seen:
                continue
            seen.add(key)
            rel = p.relative_to(folder)
            files.append({'path': str(p.resolve()), 'dataset': folder.name,
                          'relative_path': rel.as_posix(), 'bytes': p.stat().st_size})
    stamp = datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S_%f')
    out = BASE / 'review/full_real_comparison_20261103' / ('run_' + stamp)
    out.mkdir(parents=True, exist_ok=False)
    print('INVENTORY ' + str(out), flush=True)

    def digest(rec):
        return {**rec, 'sha256': sha(rec['path'])}

    aliases = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for i, rec in enumerate(pool.map(digest, files), 1):
            aliases.append(rec)
            if i % 5000 == 0:
                print(f'Inventory hashed {i}/{len(files)} files', flush=True)
    groups = defaultdict(list)
    for i, rec in enumerate(aliases):
        rec['file_id'] = f'F{i+1:06}'
        groups[rec['sha256']].append(rec)
    known = {r['image_sha256']: r for r in real['known_box_development']}
    with (OLD / 'data/train_5475.csv').open(encoding='utf-8-sig', newline='') as f:
        original_train = {r['image_sha256'] for r in csv.DictReader(f)}
    latest_train = {r['image_sha256'] for r in real['rows'] if r['split'] == 'train'}
    prior = Path(read(ROOT / 'review/latest_real_original_comparison.json')['path'])
    reuse = {r['image_sha256']: r for r in read(prior / 'manifest.json')}
    feature_bindings = read(ROOT / 'data/real_feature_binding.json')
    feature_for_image = {}
    cache = BASE / 'Qwen_PPCAM_合成预训练_20261102/cache/real'
    for r in real['rows'] + real['known_box_development']:
        p = cache / (r['id'] + '_v0.npy')
        key = str(p.resolve())
        assert key in feature_bindings
        feature_for_image[r['image_sha256']] = {'path': key, 'sha256': feature_bindings[key]}
    units, errors = [], []
    for image_sha, rr in groups.items():
        primary = rr[0]
        try:
            with Image.open(primary['path']) as im:
                im.verify()
            with Image.open(primary['path']) as im:
                width, height = im.size
        except Exception as e:
            errors.append({'sha256': image_sha, 'files': [r['path'] for r in rr], 'error': repr(e)})
            continue
        uid = 'U' + image_sha[:20]
        for rec in rr:
            rec['unit_id'] = uid
        units.append({'id': uid, 'image': primary['path'], 'image_sha256': image_sha,
                      'width': width, 'height': height, 'alias_count': len(rr),
                      'known_boxes': known.get(image_sha, {}).get('boxes', []),
                      'known_annotation_available': image_sha in known,
                      'original_training_exact_overlap': image_sha in original_train,
                      'latest_training_exact_overlap': image_sha in latest_train,
                      'prior_comparison_record': reuse.get(image_sha),
                      'cached_qwen_feature': feature_for_image.get(image_sha)})
    assert len({r['id'] for r in units}) == len(units)
    write(out / 'all_files.json', aliases)
    write(out / 'inference_units.json', units)
    write(out / 'unreadable_images.json', errors)
    counts = {'all_real_files': len(aliases), 'distinct_byte_images': len(units),
              'unreadable_distinct_images': len(errors), 'datasets': dict(Counter(r['dataset'] for r in aliases)),
              'already_compared_images': sum(r['prior_comparison_record'] is not None for r in units),
              'existing_feature_images': sum(r['cached_qwen_feature'] is not None for r in units),
              'requires_new_qwen_encoding': sum(r['prior_comparison_record'] is None and r['cached_qwen_feature'] is None for r in units),
              'image_sizes': dict(Counter(f"{r['width']}x{r['height']}" for r in units))}
    write(out / 'inventory_receipt.json', {'status': 'PASS' if not errors else 'READABLE_SUBSET_WITH_ERRORS',
          'utc': utc(), 'counts': counts, 'roots': [str(p) for p in roots],
          'all_pixel_variants_retained': True, 'all_file_aliases_retained': True,
          'reuse_only_identical_sha256': True, 'prior_comparison': str(prior),
          'script_sha256': sha(__file__), 'new_model_forwards': 0, 'updates': 0})
    write(BASE / 'review/full_real_comparison_20261103/latest_inventory.json', {'path': str(out), 'utc': utc()})
    print(json.dumps(counts, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
