import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REVIEW = ROOT / 'review'
REVIEW.mkdir(exist_ok=True)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if (REVIEW / 'local_acceptance.json').exists():
    raise SystemExit('Already finalized; no overwrite')
binding = json.loads((ROOT / 'binding.json').read_text(encoding='utf-8'))
for name, item in binding['files'].items():
    path = ROOT / name
    assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']
prior_path = Path(binding['prior_manifest'])
assert sha(prior_path) == binding['prior_manifest_sha256']
prior = json.loads(prior_path.read_text(encoding='utf-8'))
for name, item in prior['files'].items():
    path = prior_path.parent / name
    assert sha(path) == item['sha256'] and path.stat().st_size == item['bytes']

summary = json.loads((ROOT / 'results' / 'summary.json').read_text(encoding='utf-8'))
assert summary['status'] == 'candidate_correctness_pass_nearest_neighbor_increment_not_established'
assert summary['counts']['random_graphs'] == 24
assert summary['matched_all_output_shannon_identical']
assert summary['counts']['refinement_history_pairs'] == 48
assert not list((ROOT / 'results').glob('error_*.json'))
with (ROOT / 'results' / 'scaling.csv').open(encoding='utf-8-sig', newline='') as stream:
    scaling = list(csv.DictReader(stream))
last = scaling[-1]
skew = json.loads((ROOT / 'results' / 'skew_length_fixture.json').read_text(encoding='utf-8'))
skew_runs = skew['runs']
arclength_width = skew_runs['arclength']['final']['spatial_width']
uniform_width = skew_runs['uniform']['final']['spatial_width']
class_width = skew_runs['class']['final']['spatial_width']

report = f'''# 候选规则v2：推导与实测结论

日期：2026-10-21。阶段状态：受限计算规则已推导并核验；相对最近邻的原创增量未成立，不启动方法训练。

## 1. 具体规则

已经写出并实现三层计算，而非只给网络命名：

1. 物理DAG×有限状态关系上的前向/后向Boolean传播，一次求分类存在性及每个物理位置是否参与认可路径，不显式列出全部路径。
2. 以互斥部分可能世界维护概率质量，未知事实全0/全1给每个输出单独的下/上界，保留共享事实依赖。
3. 以物理弧长加权的空间区间宽度分配展开预算；分类已经确定但空间仍未决的单元仍可展开。

详见《规则推导.md》：给出支持等价性、确定性区间、弧长L1半宽界和分段一致性的证明。其适用前提为物理图DAG、已知事实身份、已给定状态资格关系、细分保持转移复合与起止配置。不是一般循环图的simple-path算法，也没有学习自然涡旋定义。

## 2. 实际核验

冻结前另一协作agent审阅了代码和证明，指出并修正：一般NFA细分仅保证存在性映射，不保证推导数一一对应；代码浮点不是严格向外舍入认证；匹配Shannon对照不是优化WMC性能基线。部分审阅后agent触发服务用量上限，未参与数值运行；不称独立P2。

正式CPU运行包含24个固定随机物理DAG、1–3个自动机状态，最多10个物理事实。每个图对所有Boolean世界核对独立DFS路径参考与隐式传播，再用BDD核对精确概率。

- 全世界Boolean核对：{summary['counts']['boolean_worlds']}。
- 部分世界包络的实际完整扩展核对：{summary['counts']['partial_world_extensions']}。
- identity细分的Boolean核对：{summary['counts']['refinement_world_cases']}。
- 两种细分粒度的完整展开历史/终值配对：{summary['counts']['refinement_history_pairs']}，全部一致。
- 与同权重、同调度显式proof oracle的历史/终值配对：{summary['counts']['matched_history_pairs']}，全部一致。
- 实际概率区间标量核对：{summary['counts']['bound_scalars']}。
- 最大标量误差：{summary['max_scalar_error']:.6g}；运行耗时约{summary['elapsed_seconds']:.3f}秒（不含设计/签名/审阅）。

另核了NFA重复推导不增加概率，以及物理有环输入确实拒绝。程序采用浮点和1e-10容差；上述数学界在精确算术中成立，当前不是机器认证区间实现。

## 3. 哪种增量确实存在

32层、每层两条并行物理边的DAG只有{last['physical_edges']}条物理边，却含{last['accepted_derivations']}条认可路径。隐式传播完成全开世界的分类和全部支持判定，未列出这些路径。相对上一阶段显式proof-DNF输入，这确实消除了路径列表爆炸。

**这只证明确定世界的表示/传播增量，不是把数十亿路径的完整概率积分变成一般线性时间。** 该构造本身是串并联图，已有解析分解就能线性求分类与支持概率；本轮将其作为强真值对照，不能拿它证明超过网络可靠性最近邻。

在特意设置的长短弧差异例中，二分一次后的归一化空间区间宽度为：

| 调度 | 空间区间宽度 |
|---|---:|
| 物理弧长权重 | {arclength_width:.9f} |
| 均匀物理输出权重 | {uniform_width:.9f} |
| 仅分类（诊断） | {class_width:.9f} |

它验证了空间目标会改变预算分配。但这是构造性调度例，解析支持概率也可直接求出；并非超过优化WMC的证据，更不是真实极光漏检/F1改进。

## 4. 相对最近邻的判断

最关键的反方结果：**匹配的多输出、同权重Shannon对照与候选逐步完全一致。** 两者初态与每次查询的Boolean输出相同，因而同一评分、并列规则和预算会给出同一展开树；这个等价性还可用逐步归纳直接证明。未获得独立于表示实现的推理策略增量。

查新进一步表明：

- RPQ provenance已有返回参与任一认可路径的所有witness edges；ICDE2022已有产品自动机、惰性和位并行优化。
- IJCAI2015 TP-compilation已有多查询、前向推理与编译交错以及anytime概率界。
- EDBT2019 S²BDD已有frontier动态规划、部分BDD、概率界与状态合并。
- SIGMOD2019已有按最大区间差选叶、动态influence/概率加权influence选变量的Shannon B&B。

本轮新增的物理弧长多输出目标与已知parent下的分段一致性，目前主要是这些方法的输出目标/表示契约实例化。没有新的状态等价、可证明复杂度提升或作者系统上的性能优势。未运行作者系统，也不作跨实现速度宣传。

**所以：数学正确性通过，旧枚举器的实现增量通过，最近邻创新门槛不通过。** 不能把前两项包装成顶会方法贡献。

## 5. 对项目的真实意义

现在有一份可执行且有证明边界的规则，明确分开了分类存在性、规则内空间参与、完整实例语义以及数值近似误差。代码可作为后续候选的强对照。

但没有新真实F1，没有更新极光模型，没有证明单帧图级标签足以辨识完整目标；事实对应、方向规则、语义资格仍不是算法学习出来的。无GPU/CPU训练、无新图像、无数据下载；旧实验和标注保持原样。

## 6. 决策

当前候选停止扩展为新方法训练。若继续追求原创，需要补出本轮尚未得到的技术，例如：在保留全部空间查询的同时，构造比现有frontier/多查询编译更强的状态合并或安全遗忘规则，并给出实际复杂度或误差优势。不能只改误差权重、名字或网络骨干。

这是一轮真实的算法推导、核验与否证结果；不是宣布论文目标完成，也不是独立P2。源码与协议先绑定再执行，绑定SHA为{sha(ROOT / 'binding.json')}。完整来源、输入、原始结果、CSV和复现清单均在本目录。
'''
(ROOT / '推导与增量审查报告.md').write_text(report, encoding='utf-8')
acceptance = {'status': 'candidate_complete_no_go_for_novel_method_training',
              'utc': datetime.now(timezone.utc).isoformat(), 'binding_sha256': sha(ROOT / 'binding.json'),
              'correctness_pass': True, 'old_enumerator_representation_increment': True,
              'nearest_neighbor_increment_established': False, 'novelty_pass': False,
              'independent_p2': False, 'training_updates': 0, 'real_f1': None,
              'prior_files_unchanged': len(prior['files'])}
(REVIEW / 'local_acceptance.json').write_text(json.dumps(acceptance, indent=2) + '\n', encoding='utf-8')
files = {}
for path in sorted(ROOT.rglob('*')):
    if path.is_file() and path.name != '复现清单.json':
        files[str(path.relative_to(ROOT)).replace('\\', '/')] = {'sha256': sha(path), 'bytes': path.stat().st_size}
(ROOT / '复现清单.json').write_text(json.dumps({'files': files, 'self_excluded': True}, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps(acceptance))
