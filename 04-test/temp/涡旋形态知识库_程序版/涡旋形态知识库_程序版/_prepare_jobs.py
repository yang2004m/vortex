"""把拼版图按每组若干张打成标注任务，供逐图说明的批量执行。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "_caption_work"
JOBS = WORK / "jobs"
SHEETS_PER_JOB = 6

manifests = {}
for path in sorted((WORK / "manifests").glob("sheet_*.jsonl")):
    rows = [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]
    manifests[path.stem] = rows

groups = [sorted(manifests)[i:i + SHEETS_PER_JOB] for i in range(0, len(manifests), SHEETS_PER_JOB)]
JOBS.mkdir(exist_ok=True)
for old in JOBS.glob("job_*.json"):
    old.unlink()
index = []
for number, names in enumerate(groups, 1):
    job_id = f"job_{number:04d}"
    payload = {
        "job": job_id,
        "output": (WORK / "out" / f"{job_id}.jsonl").as_posix(),
        "sheets": [{
            "sheet": manifests[name][0]["sheet"],
            "cases": [row["case_id"] for row in manifests[name]],
            "kinds": [row["kind"] for row in manifests[name]],
            "images": [row["image_path"] for row in manifests[name]],
        } for name in names],
    }
    path = JOBS / f"{job_id}.json"
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    index.append(str(path))
(WORK / "job_index.json").write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
print(json.dumps({"jobs": len(index), "sheets_per_job": SHEETS_PER_JOB,
                  "images_per_job": SHEETS_PER_JOB * 9, "first": index[0]}, ensure_ascii=False))
