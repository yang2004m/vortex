"""Local numeric reconstruction and descriptive reporting; no new fitting/search."""
import csv
import gzip
import json
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from arc_core import CLASSES, dump_json, length, resample, sha_file, split_grid


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def numeric_audit(root, protocol):
    out = root / 'results'
    fits = read_csv(out / 'fit_summary.csv')
    if len(fits) != 4800 or len({r['key'] for r in fits}) != 4800:
        raise AssertionError('Expected 4320 main +480 scale fit records')
    lookup = {r['key']: r for r in fits}
    groups = json.loads((root / 'inputs' / 'groups.json').read_text(encoding='utf-8'))
    group_index = {r['group_id']: r['index'] for r in groups}
    split_for = {r['group_id']: r['split'] for r in groups}
    if Counter(r['split'] for r in groups) != dict(train=72, dev=24, test=24):
        raise AssertionError('Group partition changed')
    source = np.load(root / 'inputs' / 'curves.npz', allow_pickle=False)
    piece_count, verified_records, max_error_delta = 0, 0, 0.
    with gzip.open(out / 'fitted_segments.jsonl.gz', 'rt', encoding='utf-8') as f:
        for line in f:
            fit = json.loads(line)
            row = lookup[fit['key']]
            if int(row['count']) != len(fit['pieces']) or fit['coverage'] != 1.:
                raise AssertionError('Piece count/coverage differs')
            p = source[row['view']][group_index[row['group_id']]]
            scale = float(row['scale'])
            if scale != 1.:
                p = (p - 64) * scale + 64
            runs = split_grid(p, float(row['patch_size']), float(row['shift_fraction']) * float(row['patch_size']))
            fitted_by_run = defaultdict(list)
            for piece in fit['pieces']:
                fitted_by_run[piece['run_index']].append(piece)
            actual_points, max_residual = 0, 0.
            for run_i, run in enumerate(runs):
                original = np.asarray(run['points'])
                n = min(65, max(2, int(np.ceil(length(original) / 2)) + 1))
                points, _ = resample(original, n, run['s'])
                pieces = sorted(fitted_by_run[run_i], key=lambda x: x['index_start'])
                if not pieces or pieces[0]['index_start'] != 0 or pieces[-1]['index_end'] != n - 1:
                    raise AssertionError('Run endpoints not covered')
                for left, right in zip(pieces[:-1], pieces[1:]):
                    if left['index_end'] != right['index_start']:
                        raise AssertionError('Run interval gap/overlap')
                actual_points += n
                for piece in pieces:
                    q = points[piece['index_start']:piece['index_end'] + 1]
                    a, b = np.asarray(piece['start']), np.asarray(piece['end'])
                    if piece['kind'] == 'line':
                        v = b - a
                        t = np.minimum(1., np.maximum(0., (q - a) @ v / (v @ v)))
                        distance = np.sqrt(((q - a - t[:, None] * v) ** 2).sum(axis=1))
                    else:
                        c, radius, sweep = np.asarray(piece['center']), piece['radius'], piece['sweep']
                        v = q - c
                        angle = np.arctan2(v[:, 1], v[:, 0])
                        theta = np.mod(np.sign(sweep) * (angle - piece['start_angle']), 2 * np.pi)
                        theta[np.abs(theta - 2 * np.pi) < 1e-8] = 0.
                        radial = abs(np.sqrt((v * v).sum(axis=1)) - radius)
                        boundary = np.minimum(np.sqrt(((q - a) ** 2).sum(axis=1)), np.sqrt(((q - b) ** 2).sum(axis=1)))
                        distance = np.where(theta <= abs(sweep) + 1e-8, radial, boundary)
                        if abs(piece['curvature']) > .5 + 1e-10 or len(q) < 5:
                            raise AssertionError('Radius/support constraint differs')
                    delta = abs(float(distance.max()) - piece['max_error'])
                    max_error_delta = max(max_error_delta, delta)
                    max_residual = max(max_residual, float(distance.max()))
                    if delta > 1e-7 or distance.max() > float(row['tolerance']) + 1e-7:
                        raise AssertionError('Reconstructed source error exceeds bound')
                    piece_count += 1
            if actual_points != int(row['fit_points']) or abs(max_residual - float(row['max_sample_error'])) > 1e-7:
                raise AssertionError('Point or residual summary differs')
            verified_records += 1
    if verified_records != 4800:
        raise AssertionError('Missing segment transaction')
    features = read_csv(out / 'features.csv')
    feature_lookup = {(r['group_id'], r['view'], float(r['tolerance'])): r for r in features}
    if len(feature_lookup) != 720:
        raise AssertionError('Expected 720 view/tolerance feature records')
    params = np.load(out / 'classifier_parameters.npz', allow_pickle=False)
    names = json.loads((out / 'feature_definitions.json').read_text(encoding='utf-8'))
    predictions = read_csv(out / 'predictions.csv')
    if len(predictions) != 3600 or len({(r['model'], r['tolerance'], r['group_id'], r['view']) for r in predictions}) != 3600:
        raise AssertionError('Prediction count or duplicate differs')
    max_probability_delta = 0.
    for row in predictions:
        if row['split'] != split_for[row['group_id']]:
            raise AssertionError('Group/view split leakage')
        feature = feature_lookup[(row['group_id'], row['view'], float(row['tolerance']))]
        name = row['model']
        tag = f"{name}_e{float(row['tolerance'])}"
        x = np.array([float(feature[key]) for key in names[name]])
        scaled = (x - params[f'{tag}_mean']) / params[f'{tag}_scale']
        logits = scaled @ params[f'{tag}_coef'].T + params[f'{tag}_intercept']
        weights = np.exp(logits - logits.max())
        prob = weights / weights.sum()
        recorded = np.array(json.loads(row['probabilities']))
        max_probability_delta = max(max_probability_delta, float(np.abs(prob - recorded).max()))
        if not np.isfinite(prob).all() or abs(prob.sum() - 1) > 1e-10:
            raise AssertionError('Invalid probability')
        if np.abs(prob - recorded).max() > 1e-8 or CLASSES[int(prob.argmax())] != row['predicted_class']:
            raise AssertionError('Saved classifier reconstruction differs')
    results = read_csv(out / 'feature_comparison.csv')
    for result in results:
        rows = [r for r in predictions if r['model'] == result['model'] and r['tolerance'] == result['tolerance']
                and r['split'] == result['split'] and (result['view'] == 'all' or r['view'] == result['view'])]
        cm = np.zeros((6, 6), dtype=int)
        for row in rows:
            cm[CLASSES.index(row['true_class']), CLASSES.index(row['predicted_class'])] += 1
        tp = np.diag(cm)
        denominator = cm.sum(axis=0) + cm.sum(axis=1)
        f1 = float(np.divide(2 * tp, denominator, out=np.zeros(6, dtype=float), where=denominator > 0).mean())
        accuracy = float(tp.sum() / cm.sum())
        if abs(f1 - float(result['macro_f1'])) > 1e-10 or abs(accuracy - float(result['accuracy'])) > 1e-10:
            raise AssertionError('Manual confusion-matrix metrics differ')
    for name, expected in protocol['frozen_files'].items():
        if sha_file(root / name) != expected:
            raise AssertionError('Frozen source changed during run')
    if sha_file(protocol['original_binding']['path']) != protocol['original_binding']['sha256']:
        raise AssertionError('Original binding changed')
    return dict(status='PASS_same_author_local_numeric', independent=False,
                fit_records_reconstructed=verified_records, pieces_rechecked=piece_count,
                sampled_source_point_residuals_reconstructed='all fit records, not merely sampled runs',
                max_error_reconstruction_delta=max_error_delta, feature_records=720,
                prediction_records_reconstructed=3600, max_probability_reconstruction_delta=max_probability_delta,
                metric_rows_recomputed=len(results), groups=120, split_groups=dict(train=72, dev=24, test=24),
                source_and_original_binding_sha_verified=True,
                limitation='Coverage/error check is on resampled source points. This does not establish exact continuous-error optimality or image-level extraction.')


def finalize(root, protocol, start_cpu, start_wall, prior_cpu):
    out = root / 'results'
    audit = numeric_audit(root, protocol)
    dump_json(out / 'local_numeric_audit.json', audit)
    metrics = read_csv(out / 'feature_comparison.csv')
    stability = read_csv(out / 'stability_summary.csv')
    collisions = read_csv(out / 'test_count_collisions.csv')
    confounds = read_csv(out / 'count_confounds.csv')
    diagnostic = json.loads((out / 'arc_bag_diagnostic.json').read_text(encoding='utf-8'))
    def score(name, eps=1., view='all', split='test'):
        return next(r for r in metrics if r['model'] == name and float(r['tolerance']) == eps
                    and r['view'] == view and r['split'] == split)
    primary = {name: float(score(name)['macro_f1']) for name in ('L', 'A0', 'A', 'B', 'C')}
    decision = dict(status='complete_local_cpu_pilot_only', primary_test_macro_f1=primary,
                    C_minus_A=primary['C'] - primary['A'], C_minus_B=primary['C'] - primary['B'],
                    test_clean_cross_class_count_collisions=len(collisions),
                    count_alone_is_injective=False,
                    reason='Controlled identical arc-bag translation pair has different endpoint structure regardless of benchmark accuracy',
                    next_action='Stop this bounded pilot; consider separate real-skeleton usability study, no automatic neural training',
                    real_aurora_F1_measured=False, proof_of_novelty=False, independent_acceptance=False)
    dump_json(out / 'decision.json', decision)
    table = ['| 表示 | 误差1：三观测合计 | 干净 | 坐标扰动 | 重采样 | 误差2：三观测合计 |',
             '|---|---:|---:|---:|---:|---:|']
    labels = dict(L='L 仅骨架长度', A0='A0 仅拟合数量', A='A 数量＋长度归一数量',
                  B='B 再加无序曲率/长度属性', C='C 再加空间/顺序关系')
    for name in ('L', 'A0', 'A', 'B', 'C'):
        values = [float(score(name)['macro_f1']), float(score(name, view='clean')['macro_f1']),
                  float(score(name, view='coordinate_jitter')['macro_f1']),
                  float(score(name, view='resampled')['macro_f1']), float(score(name, eps=2.)['macro_f1'])]
        table.append('| ' + labels[name] + ' | ' + ' | '.join(f'{100 * v:.2f}%' for v in values) + ' |')
    stability_table = ['| 变化 | patch | 数量不变比例 | 平均数量相对变化 | 最大相对变化 |', '|---|---:|---:|---:|---:|']
    for r in stability:
        if float(r['tolerance']) == 1.:
            stability_table.append(f"| {r['change']} | {r['patch_size']} | {100*float(r['unchanged_fraction']):.1f}% | "
                                   f"{100*float(r['mean_absolute_relative_change']):.1f}% | {100*float(r['max_absolute_relative_change']):.1f}% |")
    pooled = [r for r in confounds if r['subset'] == 'pooled' and float(r['tolerance']) == 1.]
    rho_text = '；'.join(f"patch{r['patch_size']}：{float(r['spearman_count_length']):.3f}" for r in pooled)
    if primary['C'] > primary['B']:
        relationship_text = f"C比B的主测试macro-F1高{100*(primary['C']-primary['B']):.2f}个百分点，说明这些固定关系特征在本程序分布中提供了额外可用信息。"
    else:
        relationship_text = f"C比B的主测试macro-F1变化{100*(primary['C']-primary['B']):+.2f}个百分点；本轮没有支持增加这组关系特征会改善浅层分类的证据。"
    collision_text = '\n'.join(f"- {r['group_left']}（{r['class_left']}）与{r['group_right']}（{r['class_right']}）：三个patch数量均为{r['counts_32_64_128']}；骨架长度分别{float(r['length_left']):.2f}/{float(r['length_right']):.2f}。" for r in collisions[:8])
    if not collision_text:
        collision_text = '该24组测试子集没有完全相同的三尺度计数向量；这不能证明数量表征充分，空间置换反例仍成立。'
    report = f'''# 骨架圆弧拟合首轮CPU可行性报告

本轮已完成，状态为同作者本地数值核验通过。没有训练新深度模型，没有测量真实极光F1，没有生成新图片或图库。自动化继续暂停，旧实验和原标注保持原样。

## 直接结论

“用有限圆弧拟合骨架”可以实现；“仅靠数量就判断涡旋”不能作为充分判据。主测试中A0仅数量macro-F1为{100*primary['A0']:.2f}%，A加入长度归一数量为{100*primary['A']:.2f}%，B为{100*primary['B']:.2f}%，C为{100*primary['C']:.2f}%。这些是六类程序几何分类结果，不是目标检测或自然涡旋识别结果。

{relationship_text} C包括闭合度、经典全局形状属性和已知有序骨架的转向关系，不能把差异归因于一个尚未实现的新消息传播网络。

## 固定设计与执行范围

- 6类：直线、普通圆弧、圆环、单中心螺旋、相反局部回卷、波浪。每类20参数组，共120组；每组干净/0.6坐标像素扰动/重采样三观测，共360条路径。
- 每类12/4/4组train/dev/test：72/24/24组；三观测严格同组。测试72条观测只有24个独立参数组，不把它们说成72个独立形态。
- patch32/64/128、网格平移0/半patch、误差1/2全部按预注册执行；额外两个尺度只做固定单位稳定性诊断。共4800次拟合记录、{audit['pieces_rechecked']}段。
- 只用训练集标准化和固定C=1的逻辑回归；5表示×2误差共10个固定浅层模型，未用dev挑特征、参数或误差，测试后不再训练调参。
- 每段为端点直线或最小二乘圆弧，最小圆半径2，圆弧至少5采样点，最大转角2π。DP只在这些候选区间图内最少段数，不是2008论文精确连续误差算法的复现。
- 误差检查针对重新均匀采样的点到有限圆弧/线段；不是原始整条连续曲线的Hausdorff保证。无平滑、无真实骨架分支提取。最大65点的采样上限本身限制可见的高频细节。

## 分类对比

以下为macro-F1；准确率、train/dev/test、各类混淆及全部概率见源CSV/JSON。两种误差均完整报告，主指标误差1早于实验锁定。

{chr(10).join(table)}

这些生成器在长度、转向与闭合度上并不匹配。A的“数量/长度”能间接泄露长度，因此另设L基线。不同类混合后的数量—骨架长度Spearman相关：{rho_text}。相关性不能证明因果，也不能把数量的分类成绩全归于涡旋复杂度。

## 数量稳定性

{chr(10).join(stability_table)}

网格平移测试没有删除曲线，而是重新划分patch；总段数可以仅因多次进出patch而增加。固定单位缩放同时改变对象相对patch和误差的大小，不能要求计数天然不变。另有解析样例中将坐标、patch和误差共同缩放的协变核验。扰动为理想坐标误差，不能代替真实亮度、噪声或骨架提取鲁棒性。

### 测试集中完全同计数的不同形态

共{len(collisions)}对跨类参数组在三个patch尺度上计数完全相同。最多列8对，其余保留在test_count_collisions.csv：

{collision_text}

### 保持局部曲线不变的对照

四个四分之一圆弧首先首尾组成圆周；再分别刚性平移成分离曲线。两者都是4段，弧长、绝对曲率及残差的最大数值差{diagnostic['max_local_attribute_difference']:.3g}。端点距离≤2像素且切向夹角≤30°的可连接比例从{diagnostic['original_connections'][0]:.2f}变成{diagnostic['translated_connections'][0]:.2f}。

这是计数/无序局部属性丢失位置关系的受控例子，不是自然涡旋正负样本，更不证明圆环在极光任务中应算负类。它只说明“由哪些曲线组成”和“这些曲线怎样排列”不是同一信息。

## 核验与限制

- 解析直线/半圆/整圆、反序、刚体变换、共同缩放及有噪曲线计数一致性在分类前通过，并记录analytical_checks.csv；非独立P1。
- 4800条拟合逐条从原坐标重建所有拟合采样点，重新计算有限线段/圆弧误差及覆盖；{audit['pieces_rechecked']}段复核。误差复算最大差{audit['max_error_reconstruction_delta']:.3g}。
- 从保存的浅层模型参数重算3600条概率/类别，并由混淆矩阵独立公式重算全部120行指标；概率最大差{audit['max_probability_reconstruction_delta']:.3g}。来源、协议及旧binding签名复核通过。这是同作者本地核验，不称独立P2。
- 这里只有同一组手写生成器的未见参数，没有未见生成器、自然形态标签、真实灰度图、复杂骨架分支、定位评估或部署负例。
- 有序骨架本身是强输入条件；真实图中如何稳定得到它仍未解决。人工设定波浪/螺旋不同参数分布可以让浅层分类变容易，不能将高程序分数直接外推到真实极光。

## 建议与停止点

保留“有限曲率段＋结构关系”作为可测试的表示方向；不把“拟合数量多＝涡旋”作为核心理论，不按这轮结果直接展开大模型训练。下一项若另行执行，应先用冻结规则检查真实整图骨架是否保留目标的卷曲/连接信息，分别报告提取失败与表示失败；再决定是否需要可学习的表示。

发表角度仍缺新的机制和真实标签效率证据。本轮圆弧拟合、计数、闭合度和关系统计都使用已有数学工具；程序分类成绩本身不能证明顶刊/CVPR级创新。

## 复现入口

protocol.json与freeze_receipt.json锁定代码、数据和划分；run_pilot.py拒绝覆盖已有结果。复现应在单独副本中执行prepare_pilot.py后run_pilot.py，不在当前结果目录直接重跑。当前完整产物签名见复现清单.json。尚未执行R1真实骨架、人工复核、新GPU训练或新事件验证。
'''
    (root / '可行性报告.md').write_text(report, encoding='utf-8')
    completion = dict(completed=['T0', 'T1', 'T2', 'T3', 'T4', 'T5', 'T6'],
                      not_executed=['R1', 'R2', 'R3', 'R4'],
                      scope='One fixed CPU pilot; no automatic extension',
                      utc=datetime.now(timezone.utc).isoformat())
    dump_json(root / '完成记录.json', completion)


def write_manifest(root):
    files = {}
    for p in sorted(root.rglob('*')):
        if p.is_file() and p.name != '复现清单.json':
            files[p.relative_to(root).as_posix()] = dict(bytes=p.stat().st_size, sha256=sha_file(p))
    dump_json(root / '复现清单.json', dict(
        schema=1, status='complete_local_cpu_pilot_only',
        written_utc=datetime.now(timezone.utc).isoformat(),
        python='D:\\CodexEnvs\\classification\\python.exe',
        entrypoints=['prepare_pilot.py', 'run_pilot.py'],
        manifest_self_hash_excluded=True, files=files,
        total_bytes_excluding_manifest=sum(x['bytes'] for x in files.values()),
        independent_review=False, image_files_generated=0, deep_training_updates=0,
        real_aurora_f1_evaluated=False))


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / '复现清单.json').read_text(encoding='utf-8'))
    for name, row in manifest['files'].items():
        if sha_file(root / name) != row['sha256'] or (root / name).stat().st_size != row['bytes']:
            raise AssertionError(f'Manifest mismatch: {name}')
    print(json.dumps(dict(status='MANIFEST_PASS', files=len(manifest['files']),
                          bytes=manifest['total_bytes_excluding_manifest'])))
