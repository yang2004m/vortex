"""Create a separate, portable annotation collection; never edit source labels."""
import datetime
import hashlib
import json
import pathlib
import shutil
from PIL import Image

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCE = pathlib.Path('D:/classification/领域文本长程预算对照_20261024')


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def main():
    (ROOT / 'data/images').mkdir(parents=True, exist_ok=True)
    records = []
    inputs = []
    for role, filename in [('train', 'train.json'), ('development', 'eval_labels.json')]:
        source = SOURCE / 'data' / filename
        inputs.append({'path': str(source), 'sha256': sha(source)})
        for old in json.loads(source.read_text(encoding='utf-8'))['records']:
            path = pathlib.Path(old['path'])
            assert sha(path) == old['sha256'], str(path)
            with Image.open(path) as image:
                assert image.size == (old['width'], old['height'])
            image_relative_path = f"data/images/{old['id']}{path.suffix.lower()}"
            target = ROOT / image_relative_path
            if target.exists():
                assert sha(target) == old['sha256']
            else:
                shutil.copyfile(path, target)
            records.append({
                'id': old['id'], 'filename': old['filename'], 'sha256': old['sha256'],
                'width': old['width'], 'height': old['height'],
                'dates': old['dates'], 'group_id': old['group_id'], 'split': role,
                'image_relative_path': image_relative_path, 'original_image_path': str(path),
                'reference_boxes': old['boxes'],
                'reference_annotation_revision': old['annotation_revision'],
                'reference_status': old['status'],
                'reference_is_not_new_human_confirmation': True,
            })
    assert len(records) == 321 and len({r['id'] for r in records}) == 321
    assert len({r['sha256'] for r in records}) == 321
    train = [r for r in records if r['split'] == 'train']
    dev = [r for r in records if r['split'] == 'development']
    assert len(train) == 275 and len(dev) == 46
    assert not {d for r in train for d in r['dates']} & {d for r in dev for d in r['dates']}
    records.sort(key=lambda r: (r['split'] != 'train', r['dates'], r['filename']))
    obj = {
        'schema_version': 'box-reason-v2', 'created_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'source_inputs': inputs, 'records': records,
        'scope': 'Previously used 275 training / 46 development images; not a new blind test.',
        'new_labels_created_by_prepare': 0, 'automatic_training': False,
    }
    with (ROOT / 'data/manifest.json').open('x', encoding='utf-8') as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
    print(json.dumps({'images_verified': len(records), 'train': len(train), 'development': len(dev),
                      'new_human_annotations': 0, 'source_files_modified': 0}))


if __name__ == '__main__':
    main()
