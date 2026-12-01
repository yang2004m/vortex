"""清理逐图说明里的拼版用语，并列出仍需人工复核的可疑用词。"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAPTIONS = ROOT / "图文数据集_v4_逐图说明" / "captions" / "captions.jsonl"
REPORT = ROOT / "_caption_work" / "wording_report.json"

REPLACE = [
    ("整格", "整幅"),
    ("半格", "半幅"),
    ("该格", "该图"),
    ("这一格", "这张"),
    ("每格", "每张"),
    ("格内", "框内"),
    ("格中", "框中"),
    ("格上", "图上"),
    ("格下", "图下"),
    ("本格", "本图"),
    ("格子", "图"),
    ("拼版", ""),
]

SUSPICIOUS = ["格", "拼版", "标签", "图号", "类别", "涡旋", "螺旋", "卷曲", "S 形", "Z 形",
              "S形", "Z形", "小结", "综上", "本图注", "说明："]


def main():
    rows = [json.loads(line) for line in CAPTIONS.read_text("utf-8").splitlines() if line.strip()]
    changed = 0
    hits = {}
    for row in rows:
        text = row["caption_zh"]
        for old, new in REPLACE:
            if old in text:
                text = text.replace(old, new)
        text = re.sub(r"\s+", " ", text).strip()
        if text != row["caption_zh"]:
            changed += 1
        row["caption_zh"] = text
        for word in SUSPICIOUS:
            if word in text:
                hits.setdefault(word, []).append({"case_id": row["case_id"], "caption_zh": text})
    CAPTIONS.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    REPORT.write_text(json.dumps({word: items[:30] for word, items in hits.items()},
                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"rows": len(rows), "changed": changed,
                      "suspicious": {word: len(items) for word, items in hits.items()}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
