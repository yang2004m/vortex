"""把 v3 的 5,539 张裁图切成逐图说明批次，供逐图目视标注使用。"""
import json
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent
V3 = ROOT / "图文数据集_v3_形状判读"
WORK = ROOT / "_caption_work"
BATCH_SIZE = 40

rows = [json.loads(line) for line in (V3 / "regions.jsonl").read_text("utf-8").splitlines() if line.strip()]
tasks = []
for row in rows:
    image = (V3 / row["crop"]).resolve()
    if not image.is_file():
        raise SystemExit(f"缺图：{row['case_id']} {image}")
    tasks.append({
        "case_id": row["case_id"],
        "image_path": image.as_posix(),
        "kind": "vortex" if row["source_pool"] == "manual_vortex_roi" else "nonvortex",
        "observation": row.get("shape_observation", ""),
    })

random.Random(20261127).shuffle(tasks)
WORK.mkdir(exist_ok=True)
batches = [tasks[i:i + BATCH_SIZE] for i in range(0, len(tasks), BATCH_SIZE)]
bd = WORK / "batches"
bd.mkdir(exist_ok=True)
for old in bd.glob("batch_*.jsonl"):
    old.unlink()
for index, batch in enumerate(batches, 1):
    path = bd / f"batch_{index:04d}.jsonl"
    path.write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in batch),
        encoding="utf-8",
    )
(WORK / "tasks.jsonl").write_text(
    "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in tasks), encoding="utf-8")
print(json.dumps({
    "tasks": len(tasks),
    "batches": len(batches),
    "batch_size": BATCH_SIZE,
    "avg": round(len(tasks) / len(batches), 1),
    "first": str(bd / "batch_0001.jsonl"),
}, ensure_ascii=False))
