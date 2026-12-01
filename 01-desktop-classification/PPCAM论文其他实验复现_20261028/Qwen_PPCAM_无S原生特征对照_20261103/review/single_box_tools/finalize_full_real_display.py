"""Final file-by-file box table and preview; never runs a model."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_original_ppcam import ROOT, BASE, read, write, sha, utc
from full_real_compare import max_iou


def main():
    out = Path(read(BASE / 'review/full_real_comparison_20261103/latest_inventory.json')['path'])
    assert read(out / 'supervisor_exit.json')['exit_code'] == 0
    assert read(out / 'completion_receipt.json')['status'] == 'PASS'
    for stage in ['old', 'new', 'audit']:
        receipt = read(out / (stage + '_process_exit.json'))
        assert receipt['exit_code'] == 0 and receipt['durable_wait']
    units = {u['id']: u for u in read(out / 'inference_units.json')}
    files = read(out / 'all_files.json')
    old = {r['id']: r for r in read(out / 'original_ppcam/predictions.json')}
    new = {r['id']: r for r in read(out / 'latest_qwen_psam/predictions.json')}
    assert len(files) == 28382 and len(units) == len(old) == len(new) == 6122
    exported = []
    for f in files:
        u = units[f['unit_id']]
        a, b = old[u['id']]['predictions'], new[u['id']]['predictions']
        assert len(a) <= 1 and len(b) <= 1
        exported.append({'file_id': f['file_id'], 'dataset': f['dataset'], 'source_path': f['path'],
            'image_sha256': f['sha256'], 'inference_unit': u['id'],
            'original_ppcam_box_xyxy': json.dumps(a[0]['xyxy']) if a else '',
            'latest_qwen_psam_box_xyxy': json.dumps(b[0]['xyxy']) if b else '',
            'latest_objectness_score': b[0]['score'] if b else '',
            'original_max_known_iou': max_iou(a, u['known_boxes']),
            'latest_max_known_iou': max_iou(b, u['known_boxes']),
            'old_training_exact_sha_overlap': u['original_training_exact_overlap'],
            'latest_training_exact_sha_overlap': u['latest_training_exact_overlap']})
    with (out / '所有文件_双模型框坐标.csv').open('w', encoding='utf-8-sig', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(exported[0]))
        writer.writeheader(); writer.writerows(exported)
    with (out / '所有文件_双模型框坐标.csv').open(encoding='utf-8-sig', newline='') as fp:
        check = list(csv.DictReader(fp))
    assert len(check) == len({r['file_id'] for r in check}) == len(files)
    sampled = list(units.values())[:4]
    preview = Image.new('RGB', (1320, 480 * len(sampled)), 'white')
    for i, u in enumerate(sampled):
        image_path = out / 'images' / (u['id'] + Path(u['image']).suffix.lower())
        assert sha(image_path) == u['image_sha256']
        for j, model in enumerate([None, old, new]):
            with Image.open(image_path) as im:
                im = im.convert('RGB')
            if model:
                for b in model[u['id']]['predictions']:
                    ImageDraw.Draw(im).rectangle(b['xyxy'], outline='#E69F00', width=3)
            preview.paste(im, (j * 440, i * 480))
            label = ['original image', 'original PPCAM', 'latest Qwen + PSAM'][j]
            ImageDraw.Draw(preview).text((j * 440 + 4, i * 480 + 445), label + ' #' + str(i+1), fill='black')
    preview.save(out / 'preview.png')
    counts = read(out / 'inventory_receipt.json')['counts']
    old_count = read(out / 'original_ppcam/receipt.json')['counts']
    new_count = read(out / 'latest_qwen_psam/receipt.json')['counts']
    lines = ['# 全部真实图片的双模型定位对照', '',
        f"全部{len(files)}个真实图像文件已列入图册，共{len(units)}种不同文件内容，所有增强版本保留。完全相同SHA的副本共享输出，但每个文件都有独立条目。", '',
        '原版PPCAM：不含Qwen，final100封存权重，原M3=PSA×SAF，阈值0.2，按最大连通域保留单框。',
        '最新框架：Qwen冻结视觉编码器＋PSAM残差＋目标存在性/框回归，原真实验证选择权重第6轮，阈值0.3，最高分单框。', '',
        f"新增原版完整模型推理{old_count['new_images_completed']}张，另1张一致性核查；复用219张已完成结果。",
        f"新增最新定位头推理{new_count['head_images_completed']}张，其中新Qwen视觉编码{new_count['encoder_images_completed']}张、读取已签名特征{new_count['cached_feature_images']}张；另复用219张已完成结果。",
        '参数更新0、没有训练、没有恢复旧实验、没有按真实标注调整阈值或挑选框。', '',
        '图册index.html默认逐文件显示，支持目录筛选、文件名/路径搜索、分页和可选显示已有标注。所有文件_双模型框坐标.csv包含每个文件的两组连续xyxy和空输出。', '',
        '训练集与泛化图片混合，逐图保留训练精确SHA重叠信息，不能当独立测试。部分真实标注可能漏框，未计算真实定位F1。IoU仅与已有标注比较；没有标注为不适用。', '',
        '目录覆盖：']
    lines += [f"- {k}: {v}文件" for k, v in counts['datasets'].items()]
    (out / '全量对比说明.md').write_text('\n'.join(lines), encoding='utf-8')
    write(out / 'display_receipt.json', {'status': 'PASS', 'utc': utc(), 'files_exported': len(exported),
          'all_file_ids_unique_and_covered': True, 'preview_fixed_first_four_distinct_images': [u['id'] for u in sampled],
          'new_model_forwards': 0, 'optimization_updates': 0, 'script_sha256': sha(__file__),
          'csv_sha256': sha(out / '所有文件_双模型框坐标.csv'), 'preview_sha256': sha(out / 'preview.png'),
          'visual_review': 'PENDING'})
    print('FINAL_REPORT ' + str(out / 'index.html'))


if __name__ == '__main__':
    main()
