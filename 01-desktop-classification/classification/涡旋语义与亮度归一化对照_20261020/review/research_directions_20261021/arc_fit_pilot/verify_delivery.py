"""Verify retained failure, unchanged numeric data, and the finished v2 receipt."""
import csv
import json
from pathlib import Path
import numpy as np
from arc_core import dump_json, sha_file

ROOT = Path(__file__).resolve().parent
V2 = ROOT / 'repair_v2'
manifest = json.loads((V2 / '复现清单.json').read_text(encoding='utf-8'))
for name, item in manifest['files'].items():
    if sha_file(V2 / name) != item['sha256'] or (V2 / name).stat().st_size != item['bytes']:
        raise AssertionError(f'Final artifact differs: {name}')
old_receipt = json.loads((ROOT / 'freeze_receipt.json').read_text(encoding='utf-8'))
for name, expected in old_receipt['files'].items():
    if sha_file(ROOT / name) != expected:
        raise AssertionError('Frozen v1 source changed')
old_data = np.load(ROOT / 'inputs' / 'curves.npz', allow_pickle=False)
new_data = np.load(V2 / 'inputs' / 'curves.npz', allow_pickle=False)
for name in old_data.files:
    if not np.array_equal(old_data[name], new_data[name]):
        raise AssertionError('Numerical dataset changed during serialization repair')
if sha_file(ROOT / 'inputs' / 'groups.json') != sha_file(V2 / 'inputs' / 'groups.json'):
    raise AssertionError('Data groups or splits changed')
old_core = (ROOT / 'arc_core.py').read_text(encoding='utf-8')
new_core = (V2 / 'arc_core.py').read_text(encoding='utf-8')
if old_core.replace("cell=list(run['cell'])", "cell=[int(v) for v in run['cell']]") != new_core:
    raise AssertionError('Repair changed more than integer serialization')
status = json.loads((V2 / 'results' / 'status.json').read_text(encoding='utf-8'))
if status['status'] != 'complete_local_cpu_pilot_only':
    raise AssertionError('Run not complete')
total = sum(p.stat().st_size for p in ROOT.rglob('*') if p.is_file())
if total > 50 * 1024 ** 2 or status['cpu_seconds'] > 1800:
    raise AssertionError('Budget exceeded')
if any(p.suffix.lower() in ('.png', '.jpg', '.jpeg', '.svg', '.pdf') for p in ROOT.rglob('*')):
    raise AssertionError('Unexpected image/figure output')
corrections = '''# 执行记录与表述补充

原v1在首次拟合记录JSON写出时遇到numpy.int32序列化错误，分类尚未执行。原协议、代码、输入和失败日志全部保留。repair_v2只将cell索引转换为Python整数，并增加序列化预检，重新冻结后执行同一数值实验；逐数组核验360条路径、120组参数及划分完全相同，没有看分类分数后改算法或数据。为之前的准备、失败及修复保守计入60 CPU秒，结果status另含v2准备和完整执行CPU时间。

协议中orientation字段“only rotation-invariant features”表述过强：虽然拟合属性及C的闭合度、特征值比等不直接输入绝对坐标，固定方形patch网格的切分和计数仍会随对象旋转变化。解析刚体检查针对整条拟合，不证明patch表示旋转不变。本轮未测试所有对象的网格旋转稳定性，不声称该性质。此补充不改变任何冻结参数、数值结果或源代码。

完成的只是首轮CPU程序几何试验，同作者核验，不是独立P2或真实极光检测性能验收。后续真实骨架研究、新训练均未启动。
'''
(ROOT / '执行记录与表述补充.md').write_text(corrections, encoding='utf-8')
dump_json(ROOT / 'delivery_audit.json', dict(
    status='PASS_same_author_delivery_only', old_frozen_sources_unchanged=True,
    numerical_data_and_groups_identical_across_repair=True,
    core_diff_only_integer_serialization=True, final_manifest_files_verified=len(manifest['files']),
    conservative_total_cpu_seconds=status['cpu_seconds'], artifact_bytes_before_delivery_record=total,
    new_images=0, real_aurora_f1=False, independent=False,
    final_manifest_sha256=sha_file(V2 / '复现清单.json'),
    correction_sha256=sha_file(ROOT / '执行记录与表述补充.md'),
    verifier_sha256=sha_file(Path(__file__))))
print(json.dumps(dict(status='DELIVERY_PASS', cpu_seconds=status['cpu_seconds'], total_bytes=total,
                      verified_files=len(manifest['files']))))
