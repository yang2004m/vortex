"""Run only the authorized literature CLI; no project data/model imports."""
import concurrent.futures
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent
SCRIPT = pathlib.Path(r"C:\Users\DeepLearningGroup\.codex\skills\math-modeling\tools\paper_search\scripts\hybrid_scholar.py")
QUERIES = [
    ("q1_spiral", "auroral spirals morphology"),
    ("q2_s_shape", "auroral vortex S-shaped all-sky"),
    ("q3_curl_fold", "auroral curls spirals folds morphology"),
]

def run_one(spec):
    key, query = spec
    command = [sys.executable, "-B", str(SCRIPT), "--query", query, "--limit", "8", "--json"]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, cwd=ROOT)
    (ROOT / f"{key}_stdout.txt").write_text(result.stdout, encoding="utf-8")
    (ROOT / f"{key}_stderr.txt").write_text(result.stderr, encoding="utf-8")
    parsed = None
    for start, char in enumerate(result.stdout):
        if char == "{":
            try:
                candidate = json.loads(result.stdout[start:])
            except json.JSONDecodeError:
                continue
            if isinstance(candidate, dict) and "cross_validated" in candidate:
                parsed = candidate
                break
    if parsed is not None:
        (ROOT / f"{key}_hybrid.json").write_text(json.dumps(parsed, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return {"key": key, "query": query, "command": command, "exit_code": result.returncode,
            "parsed": parsed is not None, "stats": parsed.get("stats") if parsed else None}

with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
    receipts = list(executor.map(run_one, QUERIES))
(ROOT / "query_receipt.json").write_text(json.dumps(receipts, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
print(json.dumps(receipts, ensure_ascii=False, indent=2))
