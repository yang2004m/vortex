"""Local record only. No independent P2 or method-novelty certification."""
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'results'
REVIEW = ROOT / 'review'
REVIEW.mkdir(exist_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if (REVIEW / 'local_acceptance.json').exists():
    raise SystemExit('Already finalized; do not overwrite')
binding = json.loads((ROOT / 'binding.json').read_text(encoding='utf-8'))
for relative, entry in binding['files'].items():
    path = ROOT / relative
    if sha(path) != entry['sha256'] or path.stat().st_size != entry['bytes']:
        raise RuntimeError('Frozen source mismatch: ' + relative)

old_count = 0
for old in binding['old_manifests']:
    manifest_path = Path(old['path'])
    if sha(manifest_path) != old['sha256']:
        raise RuntimeError('Old manifest changed')
    manifest = json.loads(manifest_path.read_text(encoding='utf-8-sig'))
    for relative, entry in manifest['files'].items():
        path = manifest_path.parent / relative
        if sha(path) != entry['sha256'] or path.stat().st_size != entry['bytes']:
            raise RuntimeError('Old signed file changed: ' + str(path))
        old_count += 1

summary = json.loads((RESULTS / 'summary.json').read_text(encoding='utf-8'))
assert summary['status'] == 'correctness_pass_known_baseline_not_novel_method'
assert summary['counts']['exhaustive_cases'] == 3456
assert summary['counts']['random_cases'] == 96
assert summary['counts']['named_fixtures'] == 8
assert summary['max_absolute_error'] <= 1e-11
assert summary['training_updates'] == 0
assert not list(RESULTS.glob('error_*.json'))
fixtures = json.loads((RESULTS / 'fixtures.json').read_text(encoding='utf-8'))
with (RESULTS / 'scaling.csv').open(encoding='utf-8-sig', newline='') as stream:
    scaling = list(csv.DictReader(stream))
largest = [row for row in scaling if int(row['pairs']) == 10]
by_order = {row['order']: row for row in largest}

report = f'''# 结构证据推理预研：第一阶段结果

日期：2026-10-21。状态：已知基线正确性核验完成；尚无新方法立项。

## 做了什么

实现了物理事实共享、多输出Boolean查询、ROBDD/WMC以及逐输出的保守截断界。这些是ProbLog/Scallop/provenance已有框架中的方法，不以改名方式声称原创。

运行固定的8类数学fixture、3事实全部128个非空合取式族与27个概率向量组合（共3456案例），以及4–12事实的96随机案例。后者对各已抽案例逐世界枚举，不是4–12事实全部公式的穷举。

共枚举{summary['counts']['world_assignments_enumerated']}个可能世界赋值，完成{summary['counts']['scalar_comparisons']}次标量核对、{summary['counts']['bound_intervals_checked']}个区间包含核对。BDD与直接穷举最大绝对误差为{summary['max_absolute_error']:.6g}。实际耗时约{summary['elapsed_seconds']:.3f}秒，不含设计、审阅与文件签名时间。时间限制为案例间合作式检查，不是操作系统强杀。

## 最重要的检查结果

1. 对AB或AC，共享A的正确分类概率为0.375；把两条路径误当独立事件的noisy-OR得到0.4375。复制相同解释不应增加概率。错误对照不是ProbLog或Scallop，不以击败它宣称算法优势。
2. 对A或AB，分类事件等于A。在q_A=.8、q_B=.7时，分类概率.8、B的参与概率.56、给定阳性的B参与概率.7。只保留A后，分类遗漏质量为0，但B的参与概率缺失.56。**分类计算精确不能认证空间归属完整**。这是provenance信息丢失的诊断反例，不是新定理，也未证明真实极光漏检因此产生。
3. 子段共用同一潜在事实后，重新分段的输出一致；错误地令子段独立会把.56降为.392。只说明已给定parent对应下的代数一致性，尚无自动曲线对应算法。
4. 曲线顺序由外部资格规则提供。相同事实集合的正反序在Boolean合取中完全相同，不能说BDD学习了顺序或涡旋形态。
5. 截断上下界均通过既定案例的逐查询核对；分类尾部界不能代替空间尾部界。这些是标准union-bound/WMC构造，尚无新计算优势。

## 复杂度检查

同一个10对独立双事实解释族，重排BDD变量顺序，不改变概率。grouped顺序分类/联合非终端节点分别为{by_order['grouped']['class_bdd_nodes']}/{by_order['grouped']['joint_bdd_nodes']}；interleaved顺序分别为{by_order['interleaved']['class_bdd_nodes']}/{by_order['interleaved']['joint_bdd_nodes']}。这显示编译规模受变量顺序影响。不能把给定BDD的线性评估说成整个算法一般线性，更不能把这个已知现象当新发现。

## 输出到底是什么

M_e是“e参与至少一个当前成立、事先认可的解释”的事件。它不等于唯一对象的后验，也不等于专家的完整目标真值。多个竞争或相邻解释可都成立，支持并集可能多于任一个实例。

当前概率由测试程序设定，未校准真实置信度；当前候选与事实身份已给定，未解决真实曲线提取、碎裂、错误连接及自然目标定义。无GPU更新、无CPU训练、无新图像、无新数据下载、无新的真实极光F1。

## 对论文立项的决定

正确性底线通过，**创新未通过**。多输出BDD与别名处理可以直接由既有概率逻辑查询表达，不能据此启动顶会方法训练。本阶段只建立后续新算法的对照和否证工具。

仍需解决的窄问题：当几何解释隐式且数量巨大时，能否不展开全部解释，就对所有物理位置的空间支持给出有意义的误差控制，并使停止/展开规则不依赖人为分段。必须进一步与现有多查询WMC、lineage压缩及结构化推理比较；当前没有已完成的新算法。

下一项应交付候选算法的公式、伪代码、真实增量和否证条件。若它与现成知识编译完全同构，停止该候选，不启动训练。旧4段视野与8段目标的混淆仍需在未来新的有界对照中用普通全视野模型处理，不重跑或修改旧实验。

## 记录与验收层级

冻结源码绑定SHA：{sha(ROOT / 'binding.json')}。前后核验{old_count}个旧签名文件未变。

数学代码得到另一协作agent只读审阅，预算措辞在冻结前修正。数值运行与本地核验由root完成，不能称独立P2或整个项目final complete。原始输入/概率、fixture、扩展随机案例、规模CSV、源码、协议与清单全部保留；未产生科研图，故无图像/字体验收声明。
'''
(ROOT / '阶段报告.md').write_text(report, encoding='utf-8')
acceptance = {
    'status': 'phase_complete_known_baseline_no_new_method',
    'utc': datetime.now(timezone.utc).isoformat(),
    'source_binding_sha256': sha(ROOT / 'binding.json'),
    'old_files_verified': old_count,
    'correctness_pass': True,
    'novelty_pass': False,
    'independent_p2': False,
    'real_f1': None,
    'training_updates': 0,
    'next_action': 'Algorithm design and closest-baseline comparison only; no method training',
}
(REVIEW / 'local_acceptance.json').write_text(json.dumps(acceptance, indent=2) + '\n', encoding='utf-8')
items = {}
for path in sorted(ROOT.rglob('*')):
    if path.is_file() and path.name != '复现清单.json':
        items[str(path.relative_to(ROOT)).replace('\\', '/')] = {'sha256': sha(path), 'bytes': path.stat().st_size}
(ROOT / '复现清单.json').write_text(json.dumps({'files': items, 'self_excluded': True,
    'python': 'D:/CodexEnvs/classification/python.exe', 'source_frozen_before_cpu_execution': True}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(acceptance))
