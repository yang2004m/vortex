"""Independent training-image localization visualization; no box-GT scoring."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT.parent
SOURCE = PROJECT / '补充实验_任务1_2_4_5/code'
CHECKPOINT = Path(r'D:\CodexExperiments\classification\20261014_tasks1245\training\spatial_channel\seed_2026\best.pt')
TRAIN_MANIFEST = CHECKPOINT.parent / 'input_manifest.csv'
DEFAULT_OUTPUT = Path(r'D:\CodexExperiments\classification\20261016_train_localization_seed2026')
EXPECTED_CHECKPOINT = '4f3aa4fd88777d36f6d7da0ff596a12e5858ad90c39907725229b531d2caa85e'
PROTECTED = {
    SOURCE / 'map_evaluation.py': '960a293f97fd6f5f6269d2534a7fef61249e433ad2cacbf434a7e75f860eaed5',
    PROJECT / 'codex/paper_experiment_codes/01_PPCAM分类训练/model.py': '11046c0a2c0d5fe6696cd099a7f05b1ed1b6773051e8e6d55212f9d7a510e183',
    TRAIN_MANIFEST: 'e430741731854b1f4dc96efcb102d852866f7ca16440ce52171844986607e3b9'}
sys.path.insert(0, str(SOURCE))
from map_evaluation import (sha256_file, write_json, write_csv, imagefolder_records,
    load_checkpoint_model, load_grayscale, pixels_to_tensor, extract_maps,
    minmax_normalize, component_boxes, scale_boxes, MAP_ORDER)


def log(event, **values):
    print(json.dumps({'event': event, **values}, ensure_ascii=True), flush=True)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True).encode()).hexdigest()


def freeze(path, value):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != value:
            raise ValueError('Existing manifest/config differs: '+str(path))
    else:
        write_json(path, value)


def preflight():
    import torch
    for path, expected in PROTECTED.items():
        if sha256_file(path) != expected:
            raise ValueError('Protected source/input manifest changed: '+str(path))
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ValueError('Checkpoint hash changed')
    payload = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
    if (payload.get('variant') != 'spatial_channel' or payload.get('seed') != 2026
            or payload.get('classes') != ['0', '1'] or payload.get('class_to_idx') != {'0': 0, '1': 1}):
        raise ValueError('Checkpoint class/model identity mismatch')
    del payload
    with TRAIN_MANIFEST.open(encoding='utf-8-sig', newline='') as stream:
        rows = [r for r in csv.DictReader(stream) if r['split'] == 'train']
    train_root = PROJECT / 'data/Aurora-tscam调整后/train'
    records = imagefolder_records(train_root, ['0', '1'])
    expected = {r['relative_path']: r for r in rows}
    if len(records) != 4380 or len(expected) != 4380:
        raise ValueError('Unexpected training image count')
    for index, record in enumerate(records):
        row = expected['train/'+record['id']]
        path = Path(record['path'])
        actual = sha256_file(path)
        if (actual != row['sha256'] or path.stat().st_size != int(row['size_bytes'])
                or record['label'] != int(row['class_id']) or path.resolve() != Path(row['absolute_path']).resolve()):
            raise ValueError('Training input changed: '+str(path))
        record.update(index=index+1, relative_path=record.pop('id'), sha256=actual)
        record['id'] = hashlib.sha256(record['relative_path'].encode()).hexdigest()[:16]
    if {i: sum(r['label'] == i for r in records) for i in (0, 1)} != {0: 1922, 1: 2458}:
        raise ValueError('Class counts differ')
    selection = {}
    for label, count in ((1, 12), (0, 6)):
        group = [r for r in records if r['label'] == label]
        selection[str(label)] = [group[round(i*(len(group)-1)/(count-1))]['id'] for i in range(count)]
    config = {'experiment': 'Training-set localization visualization only', 'training': False,
        'model': 'serial spatial_channel PPCAM', 'seed': 2026, 'epoch': 96,
        'checkpoint': str(CHECKPOINT), 'checkpoint_sha256': EXPECTED_CHECKPOINT,
        'classes': ['0', '1'], 'class_to_idx': {'0': 0, '1': 1},
        'input': '440x440 grayscale, bilinear, normalize(.5,.5), no augmentation',
        'class_strategy': 'fixed', 'target_class': 1, 'classifier_gate': False,
        'threshold': .2, 'connectivity': 8, 'minimum_component_area': 1,
        'box_coordinates': 'xyxy-exclusive; all components, no NMS/area filtering',
        'precision': 'FP32', 'batch_size': 1, 'total': 4380,
        'has_box_annotations': False, 'localization_F1': None,
        'normalization': 'per-image per-map minmax after bilinear resize; not probability',
        'native_map_archive': 'float32 native-resolution maps before resize/minmax',
        'heatmap_pngs': '8-bit visualization; candidates use unquantized float32 maps',
        'preview_selection': '12 positives and 6 negatives at evenly spaced filename-order positions; selected before inference',
        'source_hashes': {str(p): sha256_file(p) for p in PROTECTED},
        'runner_sha256': sha256_file(__file__),
        'gallery_source_sha256': sha256_file(ROOT/'code/gallery_html.py')}
    return records, selection, config


def atomic_image(image, path, fmt='JPEG'):
    temporary = path.with_suffix(path.suffix+'.tmp')
    image.save(temporary, format=fmt, **({'quality': 92, 'subsampling': 0} if fmt == 'JPEG' else {}))
    temporary.replace(path)


def render_panel(pixels, maps, boxes, case):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    small = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 16)
    original = np.repeat(np.uint8(np.clip(pixels, 0, 1)*255)[..., None], 3, axis=2)
    def overlay(value):
        heat = cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(value, 0, 1)*255), cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
        return Image.fromarray(np.uint8(original*.45+heat*.55))
    boxed = Image.fromarray(original.copy())
    drawing = ImageDraw.Draw(boxed)
    for item in boxes[MAP_ORDER[3]]:
        x1, y1, x2, y2 = item['box']
        drawing.rectangle((x1, y1, x2-1, y2-1), outline=(255, 64, 48), width=2)
    binary = Image.fromarray(np.repeat(np.uint8(maps[MAP_ORDER[3]] >= .2)[..., None]*255, 3, axis=2))
    tiles = [Image.fromarray(original), overlay(maps[MAP_ORDER[2]]), overlay(maps[MAP_ORDER[0]]),
             overlay(maps[MAP_ORDER[3]]), binary, boxed]
    labels = ['Original (resized view)', 'PSA heat overlay', 'Vortex-class SAF heat overlay',
              'PPCAM = PSA x SAF overlay', 'PPCAM mask (float heat >= 0.20)', 'All candidate boxes: '+str(case['box_count'])]
    panel = Image.new('RGB', (1320, 1070), 'white')
    drawing = ImageDraw.Draw(panel)
    drawing.text((12, 8), f"Training image {case['index']} | label={case['label']} | pred={case['pred_cls']} | P(vortex)={case['p_vortex']:.4f}", fill='black', font=font)
    drawing.text((12, 32), 'Seed 2026 best epoch 96 | fixed vortex class 1, ungated | no box GT / no localization F1', fill='black', font=small)
    drawing.text((12, 52), case['relative_path'], fill='black', font=small)
    for index, (tile, label) in enumerate(zip(tiles, labels)):
        x, y = (index % 3)*440, 80+(index//3)*472
        drawing.text((x+8, y), label, fill='black', font=font)
        panel.paste(tile, (x, y+28))
    ramp = np.tile(np.linspace(0, 255, 250, dtype=np.uint8), (12, 1))
    bar = cv2.cvtColor(cv2.applyColorMap(ramp, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
    panel.paste(Image.fromarray(bar), (855, 1045))
    drawing.text((12, 1040), 'Heat: per-image / per-map relative activation, not probability', fill='black', font=small)
    drawing.text((822, 1040), '0', fill='black', font=small)
    drawing.text((1115, 1040), '1', fill='black', font=small)
    return panel


def overview(output, selected_ids, cases, label):
    from PIL import Image, ImageDraw, ImageFont
    lookup = {c['id']: c for c in cases}
    if not all(identifier in lookup for identifier in selected_ids):
        return None
    width, cell_height = 1320, 260
    sheet = Image.new('RGB', (width, 48+math.ceil(len(selected_ids)/2)*cell_height), 'white')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype('C:/Windows/Fonts/arial.ttf', 18)
    draw.text((12, 10), f'TRAIN label {label} | uniformly selected before inference | Original / PPCAM / candidate boxes', fill='black', font=font)
    for index, identifier in enumerate(selected_ids):
        c = lookup[identifier]
        x, y = (index%2)*660, 48+(index//2)*cell_height
        draw.text((x+6, y+3), f"#{c['index']} pred={c['pred_cls']} P(vortex)={c['p_vortex']:.3f} boxes={c['box_count']}", fill='black', font=font)
        with Image.open(output/c['panel_path']) as panel:
            crops = [panel.crop((0,108,440,548)), panel.crop((0,580,440,1020)), panel.crop((880,580,1320,1020))]
            for column, crop in enumerate(crops):
                sheet.paste(crop.resize((216,216), Image.Resampling.LANCZOS), (x+column*220, y+30))
    path = output/'previews'/f'train_label_{label}_overview.jpg'
    atomic_image(sheet, path)
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    records, selection, config = preflight()
    log('preflight_passed', image_count=len(records), checkpoint_sha256=EXPECTED_CHECKPOINT)
    if args.preflight_only:
        return
    import msvcrt
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('a+b') as lock:
        if lock.tell() == 0:
            lock.write(b'0'); lock.flush()
        lock.seek(0); msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        for directory in ('cases', 'heatmaps', 'native_maps', 'previews'):
            (output/directory).mkdir(exist_ok=True)
        freeze(output/'config.json', config)
        freeze(output/'input_manifest.json', records)
        freeze(output/'preview_selection.json', selection)
        config_sha = sha256_file(output/'config.json')
        import numpy as np
        import torch
        from PIL import Image
        from gallery_html import write_gallery
        torch.manual_seed(2026)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        model, classes, report = load_checkpoint_model(PROJECT, CHECKPOINT, 'cuda', for_localization=True)
        if classes != ['0', '1'] or report['checkpoint_sha256'] != EXPECTED_CHECKPOINT or not report['strict']:
            raise ValueError('Strict loaded model identity mismatch')
        write_json(output/'checkpoint_load.json', report)
        first = selection['1']+selection['0']
        ordering = [next(r for r in records if r['id'] == identifier) for identifier in first]
        ordering += [r for r in records if r['id'] not in set(first)]
        cases, start = [], time.monotonic()
        state = dict(status='running', pid=os.getpid(), total=len(records), completed=0,
                     model=config['model'], seed=2026, epoch=96, threshold=.2, has_box_annotations=False)
        for record in ordering:
            case_path = output/'cases'/f"{record['id']}.json"
            if case_path.exists():
                case = json.loads(case_path.read_text(encoding='utf-8'))
                if case['config_sha256'] != config_sha or case['input_sha256'] != record['sha256']:
                    raise ValueError('Cached case binding differs: '+str(case_path))
                if any(sha256_file(output/name) != value for name, value in case['output_sha256'].items()):
                    raise ValueError('Cached visualization changed: '+str(case_path))
            else:
                pixels, original = load_grayscale(record['path'], 440)
                with torch.inference_mode():
                    result = extract_maps(model, pixels_to_tensor(pixels).to('cuda'), 'fixed', 1)
                logits = result['logits'][0].float().cpu().numpy()
                probabilities = torch.softmax(result['logits'], dim=1)[0].float().cpu().tolist()
                maps = {name: minmax_normalize(result['maps'][name][0,0].float().cpu().numpy()) for name in MAP_ORDER}
                if not all(np.isfinite(value).all() for value in maps.values()) or not np.isfinite(logits).all():
                    raise ValueError('Non-finite localization output')
                boxes = {name: component_boxes(value, .2) for name, value in maps.items()}
                case = dict(index=record['index'], id=record['id'], relative_path=record['relative_path'],
                    label=record['label'], pred_cls=int(np.argmax(logits)), p_vortex=probabilities[1],
                    logits=logits.tolist(), class_probabilities=probabilities, input_path=record['path'],
                    input_sha256=record['sha256'], config_sha256=config_sha, original_size=original,
                    evaluation_size=[440,440], selected_class=1, classifier_gate=False,
                    has_box_annotation=False, gt_boxes=None, localization_F1=None,
                    candidate_boxes_440=boxes,
                    boxes_original_xyxy_exclusive={name:scale_boxes([b['box'] for b in value],(440,440),original) for name,value in boxes.items()},
                    box_count=len(boxes[MAP_ORDER[3]]), panel_path=f"cases/{record['id']}.jpg")
                panel = render_panel(pixels, maps, boxes, case)
                atomic_image(panel, output/case['panel_path'])
                outputs = [case['panel_path']]
                for name, value in maps.items():
                    path = f"heatmaps/{record['id']}_{name}.png"
                    atomic_image(Image.fromarray(np.uint8(np.clip(value,0,1)*255)), output/path, 'PNG')
                    outputs.append(path)
                native_path = output/'native_maps'/f"{record['id']}.npz"
                temporary = native_path.with_suffix('.tmp.npz')
                np.savez_compressed(temporary, **{name:result['maps_native'][name][0,0].float().cpu().numpy() for name in MAP_ORDER})
                temporary.replace(native_path)
                outputs.append(native_path.relative_to(output).as_posix())
                case['output_sha256'] = {name:sha256_file(output/name) for name in outputs}
                write_json(case_path, case)
                del result
            cases.append(case)
            state.update(completed=len(cases), elapsed_seconds=time.monotonic()-start)
            if len(cases) == len(first) or len(cases)%100 == 0 or len(cases) == len(records):
                write_json(output/'run_status.json', state)
                rows = sorted(cases, key=lambda c:c['index'])
                write_gallery(output, rows, state)
                write_json(output/'samples.json', [{k:c[k] for k in ('index','id','relative_path','label','pred_cls','p_vortex','box_count','panel_path')} for c in rows])
                log('progress', completed=len(cases), total=len(records), elapsed_seconds=state['elapsed_seconds'])
                if len(cases) == len(first):
                    for label in ('1','0'):
                        log('preview_ready', path=overview(output,selection[label],cases,label))
        if {c['id'] for c in cases} != {r['id'] for r in records}:
            raise ValueError('Final case IDs incomplete')
        for r in records:
            if sha256_file(r['path']) != r['sha256']:
                raise ValueError('Input changed during visualization')
        if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT or any(sha256_file(p)!=v for p,v in PROTECTED.items()):
            raise ValueError('Protected source/checkpoint changed during inference')
        if sha256_file(__file__) != config['runner_sha256'] or sha256_file(ROOT/'code/gallery_html.py') != config['gallery_source_sha256']:
            raise ValueError('Visualization source changed during run')
        state.update(status='complete', completed=len(cases),
            classification_correct=sum(c['label']==c['pred_cls'] for c in cases),
            class_counts={str(i):sum(c['label']==i for c in cases) for i in (0,1)},
            no_localization_metrics_without_box_annotations=True, integrity='passed')
        write_gallery(output, sorted(cases,key=lambda c:c['index']), state)
        write_json(output/'run_status.json', state)
        write_csv(output/'predictions.csv', [{k:c[k] for k in ('index','id','relative_path','label','pred_cls','p_vortex','box_count','panel_path')} for c in sorted(cases,key=lambda c:c['index'])])
        write_json(output/'completion.json', state)
        log('complete', **state)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        report = {'status':'failed', 'error':str(error), 'traceback':traceback.format_exc()}
        write_json(ROOT/'failure.json', report)
        log('failed', **report)
        raise
