"""CPU-only provenance and arithmetic checks for a research proposal, not training."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import re
import sys

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / 'paper_review_qwen3vl_20261026'

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def save(name, obj):
    (ROOT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

pdf = Path(sys.argv[1])
md = Path(sys.argv[2])
protocol = Path(sys.argv[3])
assert digest(pdf) == 'ee075d08e67de1148d6437c6c1d481f7894183b8793905a2deb5f62664f49380'
assert digest(md) == '6c38a7ef0d47d5c87cbcd63d50f725ea988d2d03a7e97bf921003dd18c258de4'
assert digest(protocol) == '631159589a9d10c5cc2bdef13b505a72035708bf7072bd78aaee9189f91f490a'

inventory = json.loads((OLD / 'adapter_target_inventory.json').read_text(encoding='utf-8'))
pages = json.loads((OLD / 'extracted/pages.json').read_text(encoding='utf-8'))
assert len(pages) == 42
lang = inventory['language_targets']
merger = inventory['merger_targets'] if 'merger_targets' in inventory else None
assert len(lang) == 72
q, v = 4096 + 2560, 1024 + 2560
assert sum(8 * sum(x['shape']) for x in lang) == 36 * 8 * (q + v) == 2949120
extra = 4 * 8 * ((4096 + 4096) + (4096 + 2560))
assert extra == inventory['additional_merger_parameters'] == 475136
proposed = 2949120 + extra
capacity = 36 * 9 * (q + v) + 16 * q
assert capacity == proposed == inventory['proposed_total_trainable_parameters'] == 3424256

control = {
    'state': 'PROPOSED_ARITHMETIC_CHECKED_NOT_RUN',
    'baseline_language_qv_rank': 8,
    'baseline_trainable_parameters': 2949120,
    'proposed_added_merger_rank': 8,
    'proposed_added_merger_linear_modules': 8,
    'proposed_added_parameters': extra,
    'proposed_total_parameters': proposed,
    'proposed_total_lora_tensors': 160,
    'matched_language_only_control': {
        'all_36_q_and_v_modules_rank': 9,
        'q_modules_with_rank_10_layer_indices': list(range(20, 36)),
        'total_parameters': capacity,
        'keep_alpha_over_rank': 2,
        'same_initial_rank8_submatrices': 'Required; not initialized here',
        'new_rows_or_columns': 'Use separate RNG, zero LoRA B, restore training RNG; not performed',
        'target_modules': 72,
        'lora_tensors': 144,
    },
    'all_parameter_sizes_from': str(OLD / 'adapter_target_inventory.json'),
    'GPU_forward_backward_memory_resume': 'NOT_PERFORMED_FOR_THIS_RESEARCH',
    'performance_gain': 'UNKNOWN',
    'auto_launch': False,
    'new_real_optimizer_updates': 0,
    'new_synthetic_optimizer_updates': 0,
    'new_generations': 0,
}
save('parameter_control.json', control)

searches = json.loads((ROOT / 'literature/all_queries.json').read_text(encoding='utf-8'))
engine_counts = []
for s in searches:
    stats = s['result']['stats']
    engine_counts.append({'query': s['query'], 'both_engines_requested': s['both_engines_requested'], **stats})
assert len(engine_counts) == 4
assert all(x['cross_validated'] == 0 for x in engine_counts)

checks = []
for name in ['研究建议.md', '阅读核对.md', '相关工作.md']:
    p = ROOT / name
    t = p.read_text(encoding='utf-8')
    assert '\ufffd' not in t
    assert t.strip()
    checks.append({'file': name, 'bytes': p.stat().st_size, 'sha256': digest(p)})
coverage = (ROOT / '阅读核对.md').read_text(encoding='utf-8')
listed = [int(x) for x in re.findall(r'^\| (\d+) \|', coverage, re.M)]
assert listed == list(range(1, 43))
for n in [18, 24, 40]:
    assert (ROOT / 'figures' / f'page_{n}.png').is_file()

artifacts = []
for p in sorted(ROOT.rglob('*')):
    if p.is_file() and p.name != 'research_receipt.json':
        artifacts.append({'file': str(p.relative_to(ROOT)), 'bytes': p.stat().st_size, 'sha256': digest(p)})
receipt = {
    'state': 'SOURCE_READING_AND_PROPOSAL_DELIVERED',
    'timestamp_utc': datetime.now(timezone.utc).isoformat(),
    'target_direction': 'General AI and computer vision methods',
    'source_pdf': {'path': str(pdf), 'sha256': digest(pdf), 'pages': 42},
    'reading_scope': 'Main paper, tables, reference list, appendices; per-page record in 阅读核对.md',
    'reading_record': 'Human-readable assistant reading log; not an independently certified comprehension test',
    'source_page_images_actually_viewed_this_pass': [18, 24, 40],
    'architecture_page_viewed_prior_pass': 3,
    'knowledge_md': {'path': str(md), 'sha256': digest(md)},
    'current_frozen_protocol': {'path': str(protocol), 'sha256': digest(protocol), 'modified': False},
    'literature_engine_statistics': engine_counts,
    'literature_limit': 'AnySearch returned zero parsable papers. No dual-source cross-validation claimed. Primary pages verified separately. Not an exhaustive novelty proof.',
    'parameter_control_arithmetic': 'PASS',
    'utf8_and_page_index_checks': 'PASS',
    'new_GPU_experiment': False,
    'current_B_experiment_changed': False,
    'new_real_optimizer_updates': 0,
    'new_synthetic_optimizer_updates': 0,
    'new_generations': 0,
    'new_agents_spawned': 0,
    'automatic_F1_or_correctness_scoring': False,
    'scientific_novelty': 'NOT_ESTABLISHED; nearest-work overlap documented',
    'scientific_performance_improvement': 'NOT_ESTABLISHED; proposal only',
    'GPU_feasibility_for_new_targets': 'NOT_YET_VALIDATED',
    'documents': checks,
    'artifact_manifest': artifacts,
}
save('research_receipt.json', receipt)
print(json.dumps({k:receipt[k] for k in ['state','parameter_control_arithmetic','utf8_and_page_index_checks','new_real_optimizer_updates','new_generations','scientific_novelty']}, ensure_ascii=False))
