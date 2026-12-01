"""把带固定判断句的非涡旋说明分给改写任务，减少句尾重复。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPS = ROOT / "图文数据集_v4_逐图说明" / "captions" / "captions.jsonl"
WORK = ROOT / "_caption_work" / "rewrite"
GROUPS = 5

rows = [json.loads(line) for line in CAPS.read_text("utf-8").splitlines() if line.strip()]
selected = [row for row in rows
            if any(p in row["caption_zh"] for p in ("向同一暗心", "共同的卷心", "各走各的", "没有第二条亮带"))]
WORK.mkdir(parents=True, exist_ok=True)
for old in WORK.glob("*.jsonl"):
    old.unlink()
size = (len(selected) + GROUPS - 1) // GROUPS
for index in range(GROUPS):
    chunk = selected[index * size:(index + 1) * size]
    if not chunk:
        continue
    (WORK / f"in_{index + 1}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in chunk), encoding="utf-8")
print(json.dumps({"selected": len(selected), "groups": GROUPS, "per_group": size}, ensure_ascii=False))
