"""合并逐图说明、检查覆盖与长度，输出 captions/captions.jsonl 和缺失清单。"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "_caption_work"
OUT = WORK / "out"
DEST = ROOT / "图文数据集_v4_逐图说明" / "captions"

FORBIDDEN = [
    "主体拉成长条",
    "顺着主亮带的边缘看",
    "框内只辨得出局部轮廓",
    "边缘能辨",
    "走向呈弧形",
    "两段大致同向",
]


def load(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def main():
    manifests = {}
    for path in sorted((WORK / "manifests").glob("sheet_*.jsonl")):
        for row in load(path):
            manifests[row["case_id"]] = row["sheet"]

    got = {}
    bad = []
    for path in sorted(OUT.glob("*.jsonl")):
        for row in load(path):
            case = row.get("case_id")
            text = (row.get("caption_zh") or "").strip()
            if case not in manifests:
                bad.append({"file": path.name, "case_id": case, "reason": "不在清单"})
                continue
            if case in got:
                bad.append({"file": path.name, "case_id": case, "reason": "重复"})
                continue
            if not 40 <= len(text) <= 110:
                bad.append({"file": path.name, "case_id": case, "reason": f"长度 {len(text)}", "text": text})
                continue
            if any(word in text for word in FORBIDDEN):
                bad.append({"file": path.name, "case_id": case, "reason": "含模板句", "text": text})
                continue
            if re.search(r"[A-Za-z]{3,}", text):
                bad.append({"file": path.name, "case_id": case, "reason": "含英文", "text": text})
                continue
            got[case] = text

    missing = sorted(set(manifests) - set(got))
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "captions.jsonl").write_text(
        "".join(json.dumps({"case_id": case, "caption_zh": got[case]}, ensure_ascii=False) + "\n"
                for case in sorted(got)), encoding="utf-8")
    (WORK / "missing.json").write_text(json.dumps(missing, ensure_ascii=False), encoding="utf-8")
    (WORK / "bad.json").write_text(json.dumps(bad, ensure_ascii=False, indent=1), encoding="utf-8")
    lengths = [len(text) for text in got.values()]
    duplicates = Counter(text for text in got.values())
    print(json.dumps({
        "captions": len(got),
        "missing": len(missing),
        "bad": len(bad),
        "mean_len": round(sum(lengths) / max(1, len(lengths)), 1),
        "duplicate_texts": sum(1 for count in duplicates.values() if count > 1),
        "sheets_done": len(list(OUT.glob("*.jsonl"))),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
