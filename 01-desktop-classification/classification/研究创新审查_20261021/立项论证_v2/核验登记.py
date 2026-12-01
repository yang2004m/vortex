import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def check_manifest(directory, filename):
    manifest = json.loads((directory / filename).read_text(encoding='utf-8'))
    for name, metadata in manifest['files'].items():
        path = directory / name
        if digest(path) != metadata['sha256'] or path.stat().st_size != metadata['bytes']:
            raise AssertionError(str(path))
    return len(manifest['files'])


previous_research = check_manifest(ROOT.parent, '审查产物清单.json')
previous_experiment = check_manifest(PROJECT / '连接结构编辑机制对照_20261021', '复现清单.json')
binding = PROJECT / '涡旋语义与亮度归一化对照_20261020' / 'results' / 'binding.json'
assert digest(binding) == 'e33a8cd959b3d824cabfe8891b3d96f6aaa23d47093a15535069499f0f733e4c'
for name in ('资源与范围.md', '立项结论与数学反例.md'):
    assert '\ufffd' not in (ROOT / name).read_text(encoding='utf-8')
record = dict(
    date_beijing='2026-10-21',
    status='NO_GO_current_method_candidates',
    user_resource_reply='目前只有单帧与图级标签',
    new_training_updates=0,
    new_real_f1=None,
    synthetic_experiment_run=False,
    generated_images=0,
    new_expert_annotations=0,
    automation_resumed=False,
    claims_original_theorem=False,
    claims_no_possible_future_innovation=False,
    previous_research_files_verified=previous_research,
    previous_experiment_files_verified=previous_experiment,
    original_binding_unchanged=True,
    primary_novelty_exclusions=[
        dict(candidate='minimum target-relevant relation queries',
             mapping='Equivalence Class Determination; overlapping decisions map to DRD',
             sources=['https://proceedings.neurips.cc/paper/2010/hash/1e6e0a04d20f50967c64dac2d639a577-Abstract.html',
                      'https://proceedings.mlr.press/v33/javdani14.html',
                      'https://proceedings.neurips.cc/paper/2017/hash/db5cea26ca37aa09e5365f3e7f5dd9eb-Abstract.html']),
        dict(candidate='orientation spectrum/topological index alone',
             mapping='analytic ring/log-spiral counterexample; not natural class labels',
             sources=['https://arxiv.org/abs/1706.05065']),
        dict(candidate='unrestricted brightness invariance',
             mapping='global level sets classical; per-position arbitrary invariance collapses all images',
             sources=['https://scholars.ln.edu.hk/en/publications/topographic-maps-and-local-contrast-changes-in-natural-images/',
                      'https://www.csc.kth.se/cvap/abstracts/cvap191.html']),
    ],
)
record_path = ROOT / '论证记录.json'
encoded = json.dumps(record, ensure_ascii=False, indent=2)
if record_path.exists():
    assert record_path.read_text(encoding='utf-8') == encoded
else:
    record_path.write_text(encoded, encoding='utf-8')
files = {p.name: dict(sha256=digest(p), bytes=p.stat().st_size)
         for p in ROOT.iterdir() if p.is_file() and p.name != '产物清单.json'}
manifest_path = ROOT / '产物清单.json'
if manifest_path.exists():
    assert json.loads(manifest_path.read_text(encoding='utf-8'))['files'] == files
else:
    manifest_path.write_text(json.dumps(dict(files=files, self_excluded=True), ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(dict(status='PASS', previous_research_files=previous_research,
                      previous_experiment_files=previous_experiment,
                      new_files=len(files), new_training_updates=0)))
