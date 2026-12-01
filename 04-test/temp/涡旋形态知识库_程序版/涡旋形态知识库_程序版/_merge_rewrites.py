"""合并句尾改写结果：只接受改动幅度合理、仍是非涡旋口吻的条目。"""
import json
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPS = ROOT / "图文数据集_v4_逐图说明" / "captions" / "captions.jsonl"
WORK = ROOT / "_caption_work" / "rewrite"
REPORT = ROOT / "_caption_work" / "rewrite_report.json"


def load(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


old = {}
for path in sorted(WORK.glob("in_*.jsonl")):
    for row in load(path):
        old[row["case_id"]] = row["caption_zh"]

new = {}
for path in sorted(WORK.glob("out_*.jsonl")):
    for row in load(path):
        new[row["case_id"]] = row["caption_zh"].strip()

accepted, rejected = {}, []
for case, text in new.items():
    if case not in old:
        rejected.append({"case_id": case, "reason": "不在输入清单"})
        continue
    been = old[case]
    ratio = SequenceMatcher(None, been, text).ratio()
    if not 40 <= len(text) <= 110:
        rejected.append({"case_id": case, "reason": f"长度 {len(text)}", "text": text})
    elif ratio < 0.5:
        rejected.append({"case_id": case, "reason": f"改动过大 {ratio:.2f}", "text": text})
    elif any(word in text for word in ("螺旋臂", "内卷", "绕心", "格", "拼版")):
        rejected.append({"case_id": case, "reason": "用词不符", "text": text})
    else:
        accepted[case] = text

missing = sorted(set(old) - set(new))
rows = [json.loads(line) for line in CAPS.read_text("utf-8").splitlines() if line.strip()]
changed = 0
for row in rows:
    if row["case_id"] in accepted and row["caption_zh"] != accepted[row["case_id"]]:
        row["caption_zh"] = accepted[row["case_id"]]
        changed += 1
CAPS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
REPORT.write_text(json.dumps({"old": len(old), "returned": len(new), "accepted": len(accepted),
                              "changed": changed, "missing": missing,
                              "rejected": rejected}, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({"old": len(old), "returned": len(new), "accepted": len(accepted),
                  "changed": changed, "missing": len(missing), "rejected": len(rejected)},
                 ensure_ascii=False))
