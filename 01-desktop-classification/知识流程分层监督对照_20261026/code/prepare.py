"""Freeze the approved snapshot as a derived dataset, never write the annotation DB."""
from shared import *
import collections, random, sqlite3
from PIL import Image, ImageDraw

APP = Path('D:/classification/框与理由标注_20261026')
PLAN = Path('C:/Users/DeepLearningGroup/Desktop/classification/框与理由标注_20261026/review/训练方案审查_20261026_v1')
OLD = Path('D:/classification/领域文本长程预算对照_20261024')
PRODUCTION = Path('D:/classification/知识流程分层监督对照_20261026')
SHARED = '先找到连续的光带，再判断它是否有卷绕的特点涡旋极光一般不在极光带的两端'
POSITION = '位置关系仅作为辅助经验；判断以当前图片中可见的连续光带和卷绕形态为主，不因位于光带端部而直接判为非目标。'


def normalize(boxes, width, height):
    return sorted([[round(b[0]*1000/width), round(b[1]*1000/height),
                    round(b[2]*1000/width), round(b[3]*1000/height)] for b in boxes])


def rationale(process, reason=''):
    return '\n'.join(x for x in [('判断步骤：\n' + process) if process.strip() else '',
                                ('主要依据：' + reason) if reason.strip() else ''] if x)


def crop_views(image, box, outdir, name):
    w, h = image.size
    cx, cy = (box[0]+box[2])/2, (box[1]+box[3])/2
    bw, bh = (box[2]-box[0])*1.5, (box[3]-box[1])*1.5
    crop = [max(0, math.floor(cx-bw/2)), max(0, math.floor(cy-bh/2)),
            min(w, math.ceil(cx+bw/2)), min(h, math.ceil(cy+bh/2))]
    views = []
    for suffix, region in [('full', [0, 0, w, h]), ('crop', crop)]:
        im = image.crop(tuple(region))
        ratio = 448 / max(im.size)
        rw, rh = max(1, round(im.width*ratio)), max(1, round(im.height*ratio))
        px, py = (448-rw)//2, (448-rh)//2
        canvas = Image.new('RGB', (448, 448), (0, 0, 0))
        canvas.paste(im.resize((rw, rh), Image.Resampling.BICUBIC), (px, py))
        marked = [(box[0]-region[0])*ratio+px, (box[1]-region[1])*ratio+py,
                  (box[2]-region[0])*ratio+px, (box[3]-region[1])*ratio+py]
        ImageDraw.Draw(canvas).rectangle(marked, outline=(30, 220, 245), width=1)
        path = outdir / (name + '_' + suffix + '.png')
        canvas.save(path)
        views.append({'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path),
                      'crop_xyxy_original': region, 'marked_box_xyxy_canvas': marked,
                      'resize': [rw, rh], 'padding': [px, py]})
    return views


def main():
    for folder in ['data/images', 'data/region_views', 'data/source', 'results', 'logs', 'review', 'cache/hf', 'cache/torch', 'tmp']:
        (ROOT / folder).mkdir(parents=True, exist_ok=True)
    assert not (ROOT / 'protocol.json').exists(), 'Never overwrite an existing study'
    plan_binding = read(PLAN / '方案来源签名.json')
    for x in plan_binding['files']:
        assert sha(PLAN / x['path']) == x['sha256'], x['path']
    for src, target in [(PLAN/'inputs/annotation_snapshot.sqlite3', 'annotations.sqlite3'),
                        (PLAN/'inputs/涡旋极光的形状特点.md', 'knowledge.md'),
                        (PLAN/'训练方案_待审查.md', 'approved_plan.md'),
                        (PLAN/'现状快照.json', 'reviewed_data_summary.json'),
                        (PLAN/'方案来源签名.json', 'reviewed_plan_binding.json')]:
        shutil.copyfile(src, ROOT/'data/source'/target)
    assert sha(ROOT/'data/source/knowledge.md') == '6c38a7ef0d47d5c87cbcd63d50f725ea988d2d03a7e97bf921003dd18c258de4'
    manifest = read(APP / 'data/manifest.json')
    original = {x['id']: x for x in manifest['records']}
    with sqlite3.connect('file:' + str(ROOT/'data/source/annotations.sqlite3').replace('\\','/') + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        rows = db.execute('SELECT * FROM revisions ORDER BY seq').fetchall()
    latest = {}
    for row in rows:
        assert row['annotator'] == '我的标注'
        latest[row['image_id']] = {'payload': json.loads(row['payload']), 'revision': row['revision']}
    assert len(latest) == 29
    train, dev, region_tasks, global_tasks, changes, excluded = [], [], [], [], [], []
    for old in manifest['records']:
        assert sha(APP/old['image_relative_path']) == old['sha256']
        path = ROOT / 'data/images' / (old['id'] + '.jpg')
        shutil.copyfile(APP/old['image_relative_path'], path)
        with Image.open(path) as source:
            im = source.convert('RGB')
        assert im.size == (old['width'], old['height'])
        rec = {k: old[k] for k in ['id', 'filename', 'sha256', 'width', 'height', 'dates', 'group_id', 'split']}
        rec['path'] = path.relative_to(ROOT).as_posix()
        if old['split'] == 'development':
            dev.append(dict(rec, boxes=old['reference_boxes']))
            continue
        fresh = latest.get(old['id'])
        if fresh is None:
            rec.update(boxes=copy_boxes(old['reference_boxes']), full_label_eligible=True,
                       box_origin='legacy_human_annotation', source_status=old['reference_status'],
                       review_state='not_reannotated', process_origin='user_authorized_shared_template',
                       process=SHARED, region_reasons_missing=True)
        else:
            p = fresh['payload']
            positives = [z['box'] for z in p['regions'] if z['judgment'] == 'target']
            # Approval permits using explicit local judgments from draft records, not fabricating full-image completeness.
            eligible = (p['image_assessment'] == 'target_present' and p['coverage'] == 'whole_image_checked'
                        and bool(positives) and all(z['judgment'] != 'uncertain' for z in p['regions']))
            if p['image_assessment'] == 'no_target':
                eligible = (p['coverage'] == 'whole_image_checked' and bool(p['image_reason'].strip())
                            and all(z['judgment'] == 'non_target' for z in p['regions']))
            rec.update(boxes=copy_boxes(positives), full_label_eligible=eligible,
                       box_origin='user_reannotation_snapshot', source_status=p['status'], source_revision=fresh['revision'],
                       review_state='draft_labels_used_by_explicit_experiment_authorization',
                       process_origin='user_written' if p['image_process'].strip() else 'missing_not_filled',
                       process=p['image_process'], source_image_assessment=p['image_assessment'],
                       source_coverage=p['coverage'], region_reasons_missing=any(not z['reason'].strip() for z in p['regions']))
            if not eligible:
                excluded.append({'id': old['id'], 'filename': old['filename'], 'reason': 'Full-image conclusion/coverage/reason or uncertainty is incomplete; use only explicit local labels.'})
            for z in p['regions']:
                if z['judgment'] == 'uncertain':
                    continue
                assert z['judgment'] in ['target', 'non_target']
                task_id = old['id'] + '_' + z['id']
                views = crop_views(im, z['box'], ROOT/'data/region_views', task_id)
                region_tasks.append({'task_id': task_id, 'kind': 'region', 'image_id': old['id'],
                                     'box': z['box'], 'label': z['judgment'], 'views': views,
                                     'primary_target': json.dumps({'decision': z['judgment']}, separators=(',', ':')),
                                     'manual_process': z['analysis_process'], 'manual_reason': z['reason'],
                                     'manual_evidence_boxes': z['evidence_boxes'],
                                     'manual_aux': rationale(z['analysis_process'], z['reason']),
                                     'reason_missing': not bool(z['reason'].strip()),
                                     'source_annotation_status': p['status'], 'source_revision': fresh['revision']})
        train.append(rec)
        if rec['full_label_eligible']:
            global_tasks.append({'task_id': rec['id'], 'kind': 'global', 'image_id': rec['id'],
                                 'primary_target': json.dumps(normalize(rec['boxes'], rec['width'], rec['height']), separators=(',', ':')),
                                 'manual_aux': rationale(rec['process']) if fresh else SHARED,
                                 'aux_origin': rec['process_origin'], 'reason_missing': True})
        changes.append({'id': rec['id'], 'filename': rec['filename'], 'old_boxes': old['reference_boxes'],
                        'new_boxes': rec['boxes'], 'box_origin': rec['box_origin'],
                        'coordinates_unchanged_for_inherited': fresh is not None or rec['boxes'] == old['reference_boxes'],
                        'full_label_eligible': rec['full_label_eligible'], 'source_status': rec['source_status'],
                        'process_origin': rec['process_origin'], 'process': rec['process']})
    assert len(train) == 275 and len(dev) == 46 and len(region_tasks) == 49
    assert collections.Counter(x['label'] for x in region_tasks) == {'target': 27, 'non_target': 22}
    assert not {d for x in train for d in x['dates']} & {d for x in dev for d in x['dates']}
    global_tasks.sort(key=lambda t: t['task_id']); region_tasks.sort(key=lambda t: t['task_id'])
    for task in global_tasks + region_tasks:
        task['aux_by_arm'] = {'K0': '', 'K1': SHARED, 'K2': task['manual_aux']}
    order = []
    def stream(tasks, seed):
        rng = random.Random(seed)
        while True:
            ids = [t['task_id'] for t in tasks]
            rng.shuffle(ids)
            yield from ids
    gi, ri = stream(global_tasks, 26), stream(region_tasks, 1026)
    for step in range(1, 1201):
        order.append({'step': step, 'tasks': [next(gi), next(gi), next(gi), next(ri)]})
    dump(ROOT/'data/train.json', {'records': train}, new=True)
    dump(ROOT/'data/development_labels.json', {'records': dev}, new=True)
    dump(ROOT/'data/development_inputs.json', {'records': [{k: v for k, v in x.items() if k != 'boxes'} for x in dev]}, new=True)
    dump(ROOT/'data/tasks.json', {'tasks': global_tasks + region_tasks}, new=True)
    dump(ROOT/'data/order.json', {'updates': order, 'mix': '3 complete-label global images + 1 explicitly labeled region per update; paired for all arms.'}, new=True)
    dump(ROOT/'data/derived_overlay.json', {'shared_template_verbatim': SHARED, 'position_interpretation_approved': POSITION,
                                         'images': changes, 'excluded_from_full_image_labels': excluded,
                                         'original_annotation_database_modified': False}, new=True)
    for name in ['runtime_bias_contract.json']:
        shutil.copyfile(OLD/'data'/name, ROOT/'data'/name)
    shutil.copyfile(Path('D:/classification/教师接口试测_20261023/asset_manifest.json'), ROOT/'data/source/model_asset_manifest.json')
    shutil.copyfile(Path('D:/classification/领域文本三组2400步对照_20261025/review/pilot_visual_cases.json'), ROOT/'review/pilot_visual_cases.json')
    oldp = read(OLD/'protocol.json')
    p = {'experiment': '固定全文知识输入与分层流程监督', 'date': '2026-10-26',
         'authorization': 'Human approved the reviewed three-arm plan on 2026-10-26, including shared template, soft position prior and three independent1200-step runs.',
         'production_root': str(PRODUCTION), 'runtime_python': oldp['runtime_python'],
         'dependency_root': str(OLD/'deps'), 'model_id': oldp['model_id'], 'revision': oldp['revision'],
         'model_path': oldp['model_path'], 'input': oldp['input'], 'adapter': oldp['adapter'],
         'arms': ['K0', 'K1', 'K2'], 'shared_template': SHARED, 'position_interpretation': POSITION,
         'knowledge_sha256': sha(ROOT/'data/source/knowledge.md'), 'knowledge_verbatim_every_input': True,
         'training': {'seed': 26, 'effective_batch': 4, 'micro_batch': 1, 'updates_each': 1200,
                      'lr': 1e-4, 'weight_decay': .01, 'betas': [.9, .999], 'grad_clip': 1.,
                      'schedule': 'constant', 'augmentation': 'none', 'checkpoints': [300, 600, 900, 1200],
                      'primary_loss_weight': 1., 'auxiliary_loss_weight': .2,
                      'loss': 'Mean CE per primary/aux span then weighted sum, image/task mean then batch mean. No knowledge/prompt CE.',
                      'causal_layout': 'Primary assistant answer completed first; optional separate user/assistant rationale turn afterward. K0 never receives a rationale target or suffix.',
                      'interpretation': 'Post-answer rationale auxiliary supervision, not proof of internal reasoning steps or process-before-answer inference.',
                      'AMP': {'initial_scale': 128., 'max_skips_entire_study': 24, 'same_batch_RNG_retry': True},
                      'init': 'Same original signed base + identical fresh rank8 LoRA/empty optimizer/scaler/RNG, never historical A/B/C weights.',
                      'max_sequence_tokens': 2600, 'task_mix': [3, 1]},
         'evaluation': {'stages': [600, 1200], 'final': 1200, 'whole_image_generations': 322,
                        'common_untrained_baseline': 46, 'trained_global_generations': 276,
                        'generation_max_tokens': 160, 'generation_max_seconds': 90, 'greedy': True,
                        'primary_output': 'Stop on first complete JSON value, strict schema checked separately; never repair coordinates or reask.',
                        'loss_forwards': 322, 'loss_token_weighting_reported': True,
                        'region_teacher_forced_diagnostic_forwards': 196,
                        'region_diagnostic': '49 TRAINING regions at common baseline and final3 arms, no generation; not heldout classification accuracy.',
                        'reason_generation_forwards': 0, 'explanation_quality': 'Human review pending; no model self-score or automatic causal claim.',
                        'role': 'Previously used46 date-separated development images, not blind test; existing GT may omit targets.',
                        'automatic_F1': False, 'automatic_TP_FP_FN': False,
                        'automatic_accuracy_judgment': False,
                        'human_review': 'User inspects original images and predictions; legacy boxes are optional references only.',
                        'manual_prediction_labels': ['correct', 'incorrect', 'uncertain'],
                        'no_best_checkpoint_selection': True, 'all_stage_locks_before_evaluation': True},
         'budget': {'real_optimizer_unique_updates': 3600, 'actual_update_starts_max': 3840,
                    'synthetic_optimizer_updates_max': 3, 'preflight_real_forwards': 0,
                    'synthetic_generation_calls_max': 1, 'generation_calls_max': 322,
                    'wall_seconds_max': 12*3600, 'new_disk_GiB': 4, 'disk_free_floor_GiB': 20,
                    'automatic_resume': False, 'automatic_extension': False},
         'counts': {'source_train_images': 275, 'development_images': 46, 'human_reannotated_images': 29,
                    'template_images': 246, 'global_tasks': len(global_tasks), 'region_tasks': len(region_tasks),
                    'full_image_label_exclusions': len(excluded),
                    'unique_images_in_actual_tasks': len({t['image_id'] for t in global_tasks+region_tasks})}}
    p['latest_human_steering'] = 'No final F1 or automatic correctness scoring; the user judges predictions manually.'
    dump(ROOT/'protocol.json', p, new=True)
    dump(ROOT/'review/data_preparation.json', {'state': 'PASS', 'time': utc(), 'counts': p['counts'],
         'all321_image_SHA_verified': True, 'inherited246_coordinates_exact': True,
         'knowledge_bytes_exact': True, 'source_DB_modified': False,
         'pending_full_image_examples': excluded, 'uncertain_regions_not_negative': 1,
         'source_reviewed_snapshot_SHA': sha(ROOT/'data/source/annotations.sqlite3'),
         'real_optimizer_updates': 0, 'generations': 0}, new=True)
    print(json.dumps({'state': 'DATA_PREPARED', **p['counts']}), flush=True)


def copy_boxes(boxes):
    return [list(b) for b in boxes]


if __name__ == '__main__':
    main()
