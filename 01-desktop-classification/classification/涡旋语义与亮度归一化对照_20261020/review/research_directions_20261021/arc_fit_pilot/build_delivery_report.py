import csv
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
from arc_core import dump_json, sha_file

ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / '复现清单.json'
if sys.argv[1:] == ['--verify']:
    receipt = json.loads(MANIFEST.read_text(encoding='utf-8'))
    for name, row in receipt['files'].items():
        if sha_file(ROOT / name) != row['sha256'] or (ROOT / name).stat().st_size != row['bytes']:
            raise AssertionError(f'Delivery file differs: {name}')
    print(json.dumps(dict(status='FINAL_MANIFEST_PASS', files=len(receipt['files']),
                          bytes=sum(r['bytes'] for r in receipt['files'].values()))))
    raise SystemExit(0)
if MANIFEST.exists():
    raise RuntimeError('Final delivery already exists')
v2 = ROOT / 'repair_v2'
audit = json.loads((ROOT / 'delivery_audit.json').read_text(encoding='utf-8'))
if audit['status'] != 'PASS_same_author_delivery_only':
    raise AssertionError('Delivery audit has not passed')
control = json.loads((ROOT / 'spatial_count_map_control_result.json').read_text(encoding='utf-8'))
cp = json.loads((ROOT / 'spatial_count_map_control_protocol.json').read_text(encoding='utf-8'))
if sha_file(ROOT / 'spatial_count_map_control.py') != cp['source_sha256']:
    raise AssertionError('Supplementary control source changed')
control_table = ['| patch大小 | 容差 | 每个patch的数量图完全相同 | 原连接率 | 旋转后连接率 |',
                 '|---:|---:|---|---:|---:|']
for r in control['comparisons']:
    control_table.append(f"| {r['patch_size']} | {r['tolerance']:.0f} | {'是' if r['count_maps_equal'] else '否'} | "
                         f"{r['original_connections'][0]:.2f} | {r['rotated_connections'][0]:.2f} |")
with (v2 / 'results' / 'predictions.csv').open(encoding='utf-8-sig', newline='') as f:
    errors = [r for r in csv.DictReader(f) if r['model'] == 'C' and float(r['tolerance']) == 1.
              and r['split'] == 'test' and r['correct'] == '0']
error_text = '\n'.join(f"- {r['group_id']} / {r['view']}：真类{r['true_class']}，预测{r['predicted_class']}。" for r in errors)
if not error_text:
    error_text = '该固定设置没有测试分类错误。'
report = '''# 首轮CPU测试交付：圆弧数量与结构关系

已完成一次固定CPU可行性测试及同作者本地数值核验。主结果是六类程序几何分类，不是真实极光定位F1。120参数组分为72训练、24开发、24测试，三种观测同组，未按测试成绩改参数。

| 表示 | 主测试macro-F1 |
|---|---:|
| 三尺度拟合总数 | 57.39% |
| 数量加长度归一 | 78.43% |
| 再加曲率与弧长等属性 | 90.26% |
| 再加空间、转向和连接关系 | 98.61% |

这些浅层模型在相同固定划分下比较；主设置是事先固定的1坐标像素拟合容差。另一容差2的全部结果在下方报告和源CSV中，不以其更高分替换主结果。测试只有24参数组、72相关观测，98.61%对应72条中1条错误，不能包装成大规模泛化证据。

## 最值得保留的发现

1. 仅数量很容易受噪声与分块影响。主容差下0.6坐标像素扰动使仅数量的macro-F1从干净的68.06%变成29.91%；这不是“涡旋更复杂”的可靠指标。
2. 无序属性已有很强作用；固定关系特征在主设置比B提高8.35个百分点。不过C一次增加了45维特征，包括经典闭合度、全局形状比、有序骨架转向等，未分别消融。不能宣称已证明某个新patch交流机制有效。
3. 整体计数与每patch计数图都可能丢失连接方向；下方受控解析例子进一步核查这一点。

数量基线A/A0是三个尺度的总数及长度归一总数，没有训练完整二维计数图网络。这里的分类对比本身不能否定所有保留位置的patch计数方法，也没有比较深度模型。补充对照才针对“每patch计数相同”这一更强条件。

## 补充对照：每个patch数量都不变

在主分类输出产生前，另行锁定了一个小解析对照；不修改主协议，不训练或选择任何模型。四段四分之一圆弧原来顺畅组成圆周；将每段在自己的包围框中心旋转180度，仍留在原patch内。各patch计数、弧长与绝对曲率保持相同，切向却不再顺畅连接。

''' + '\n'.join(control_table) + '''

连接率定义为：每段终点到其他段最近起点不超过2倍容差，且切向夹角不超过30度。这个已知分量的受控例子表明需要保留方向/位置等信息；不把圆环或旋转后的构型标成自然极光正负，也不声称解决了骨架提取。

## 主设置C的实际错误

''' + error_text + '''

所有表示、容差、观测和划分的逐条概率与类别在repair_v2/results/predictions.csv；混淆矩阵在confusion_matrices.json。没有删除这一错误，也没有为修正它再训练。

## 下一步判断

值得继续验证“曲率段＋结构关系”能否适用于真实图像，但当前证据不足以证明新的通用模型或论文创新。最关键的下一关是从真实整图中稳定获得骨架及关系，而不是继续提高这个简单程序分类分数。下一阶段应把提取失败和几何表示失败分开记账，并补充复杂真实形态的语义复核。本轮到此停止，没有启动真实骨架测试、新训练、图库或自动化。

## 执行记录与补充限制

''' + (ROOT / '执行记录与表述补充.md').read_text(encoding='utf-8') + '''

主数值源和模型参数位于repair_v2/results，冻结协议位于repair_v2/protocol.json。原v1错误和所有版本保留；delivery_audit.json核验修复前后路径数组及划分完全一致，冻结原文件未改。主运行状态记录490.21875 CPU秒（含60秒保守计入前序准备/失败/修复）；补充解析对照约0.55 CPU秒。所有新产物约7MiB，未超过50MiB预算。无新深度训练、图像文件或真实极光评估。

以下为主实验完整方法、结果及局限，数值保持原样。

---

''' + (v2 / '可行性报告.md').read_text(encoding='utf-8')
(ROOT / '可行性报告.md').write_text(report, encoding='utf-8')
files = {}
for p in sorted(ROOT.rglob('*')):
    if p.is_file() and p != MANIFEST:
        files[p.relative_to(ROOT).as_posix()] = dict(bytes=p.stat().st_size, sha256=sha_file(p))
total = sum(r['bytes'] for r in files.values())
if total > 50 * 1024 ** 2:
    raise AssertionError('Artifact budget exceeded')
dump_json(MANIFEST, dict(
    status='complete_local_cpu_pilot_only', written_utc=datetime.now(timezone.utc).isoformat(),
    files=files, total_bytes_excluding_manifest=total, manifest_self_hash_excluded=True,
    v1_failed_retained=True, v2_complete=True, additional_analytic_control_complete=True,
    frozen_old_experiments_unchanged=True, independent_review=False,
    real_aurora_F1_evaluated=False, new_images=0, deep_training_updates=0,
    automation_resumed=False))
print(json.dumps(dict(status='FINAL_DELIVERY_WRITTEN', files=len(files), bytes=total)))
