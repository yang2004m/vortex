"""Preserve actual two-engine discovery attempts and their raw status."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
import json

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = Path(r'C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\paper_search\scripts\hybrid_scholar.py')
QUERIES = ['auroral spiral formation', 'semantic loss topology deep learning',
           'weakly supervised curve segmentation synthetic']


def run_query(index, query):
    run = subprocess.run([sys.executable, '-B', str(SCRIPT), '--query', query,
                          '--limit', '8', '--json'], capture_output=True, timeout=75)
    stdout = run.stdout.decode('utf-8', errors='replace')
    stderr = run.stderr.decode('utf-8', errors='replace')
    (ROOT/'search'/f'hybrid_{index}_stdout.txt').write_text(stdout, encoding='utf-8')
    (ROOT/'search'/f'hybrid_{index}_stderr.txt').write_text(stderr, encoding='utf-8')
    return dict(query=query, exit_code=run.returncode,
                stdout=f'search/hybrid_{index}_stdout.txt', stderr=f'search/hybrid_{index}_stderr.txt',
                note='Actual raw outputs; failures/empty engines are not cross-validation.')


with ThreadPoolExecutor(max_workers=3) as pool:
    results = [future.result() for future in as_completed([pool.submit(run_query, i, q) for i, q in enumerate(QUERIES)])]
(ROOT/'search/hybrid_attempts.json').write_text(json.dumps(results, indent=2), encoding='utf-8')
print(json.dumps(results, indent=2))
