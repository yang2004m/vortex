"""Read-only checks of previous artifacts; sign only this new research directory."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT.parent


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


binding = BASE / '涡旋语义与亮度归一化对照_20261020' / 'results' / 'binding.json'
if sha(binding) != 'e33a8cd959b3d824cabfe8891b3d96f6aaa23d47093a15535069499f0f733e4c':
    raise AssertionError('Original binding differs')
pilot = BASE / '连接结构编辑机制对照_20261021'
m = json.loads((pilot / '复现清单.json').read_text(encoding='utf-8'))
for name, value in m['files'].items():
    p = pilot / name
    if sha(p) != value['sha256'] or p.stat().st_size != value['bytes']:
        raise AssertionError('Previous artifact differs: ' + name)
decision = json.loads((pilot / 'results' / 'mechanism_decision.json').read_text(encoding='utf-8'))
if decision['status'] != 'gate_failed_stop_candidate':
    raise AssertionError('Previous decision differs')
report = (ROOT / '研究立项审查.md').read_text(encoding='utf-8')
if '\ufffd' in report:
    raise AssertionError('Invalid text replacement character')
sources = [
    ('https://annals.math.princeton.edu/2010/171-1/p02', 'publisher abstract; author text checked by parallel review'),
    ('https://proceedings.mlr.press/v235/jones24a.html', 'official abstract and metadata'),
    ('https://proceedings.neurips.cc/paper_files/paper/2024/hash/a9a3f0e4a95cb273867931369c8fc3b1-Abstract.html', 'official abstract and metadata'),
    ('https://proceedings.mlr.press/v337/lu26b.html', 'official abstract and metadata'),
    ('https://proceedings.neurips.cc/paper_files/paper/2023/hash/19ded4cfc36a7feb7fce975393d378fd-Abstract-Conference.html', 'official abstract; PMC author manuscript sections'),
    ('https://experts.illinois.edu/en/publications/a-bayesian-multiple-hypothesis-approach-to-contour-grouping-2/', 'author institution abstract and bibliographic record'),
    ('https://agupubs.onlinelibrary.wiley.com/doi/full/10.1029/2023JA031778', 'publisher article sections'),
    ('https://aps.chinare.org.cn/EN/10.12429/j.advps.2025.0042', 'publisher metadata; article text checked by parallel review'),
    ('https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2024JA032870', 'publisher abstract and image-method sections'),
    ('https://agupubs.onlinelibrary.wiley.com/doi/abs/10.1029/2001ja900093', 'publisher abstract and metadata'),
    ('https://agupubs.onlinelibrary.wiley.com/doi/10.1029/2026JA035329', 'publisher abstract and metadata'),
    ('https://cvpr.thecvf.com/Conferences/2026/ReviewerGuidelines', 'official review criteria'),
]
record = dict(
    date_beijing='2026-10-21',
    status='research_review_complete_no_new_training_recommended',
    original_binding_unchanged=True,
    previous_manifest_files_verified=len(m['files']),
    new_optimizer_updates=0,
    new_real_annotations=0,
    images_generated=0,
    automation_resumed=False,
    exact_novel_method_identified=False,
    systematic_review=False,
    training_authorization_created=False,
    search_skill='双引擎论文搜索 (tool only; not math modeling role workflow)',
    saved_searches=['scholar_curve_invariance.json', 'scholar_generative_programs.json'],
    raw_cross_validation_not_content_verification=True,
    primary_checks=[dict(url=u, depth=d) for u, d in sources],
)
(ROOT / '审查记录.json').write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
files = {
    p.name: dict(sha256=sha(p), bytes=p.stat().st_size)
    for p in ROOT.iterdir() if p.is_file() and p.name != '审查产物清单.json'
}
manifest = ROOT / '审查产物清单.json'
if manifest.exists():
    previous = json.loads(manifest.read_text(encoding='utf-8'))
    if previous['files'] != files:
        raise AssertionError('Research manifest differs; do not overwrite')
else:
    manifest.write_text(json.dumps(dict(files=files, self_hash_excluded=True), ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(dict(status='PASS', previous_files=len(m['files']), research_files=len(files), new_updates=0), ensure_ascii=False))
