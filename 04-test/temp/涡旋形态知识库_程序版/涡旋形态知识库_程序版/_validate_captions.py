"""检查 v4 说明的覆盖、长度、重复度和模板残留，输出质检报告。"""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V3 = ROOT / "图文数据集_v3_形状判读"
CAPTIONS = ROOT / "图文数据集_v4_逐图说明" / "captions" / "captions.jsonl"
REPORT = ROOT / "_caption_work" / "quality_report.json"

FORBIDDEN = [
    "主体拉成长条", "顺着主亮带的边缘看", "框内只辨得出局部轮廓",
    "边缘能辨", "走向呈弧形", "两段大致同向", "能辨出外轮廓",
]


def load(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def shingles(text, size=8):
    return {text[i:i + size] for i in range(max(0, len(text) - size + 1))}


def main():
    captions = load(CAPTIONS)
    index = {row["case_id"]: row["caption_zh"] for row in captions}
    source = load(V3 / "regions.jsonl")
    expected = {row["case_id"] for row in source}

    texts = list(index.values())
    lengths = [len(text) for text in texts]
    exact = Counter(texts)
    sentences = [len(re.findall(r"[。！？]", text)) for text in texts]
    grams = Counter()
    for text in texts:
        grams.update(shingles(text, 8))
    shared = [(gram, count) for gram, count in grams.most_common(30) if count > 3]

    template_texts = {row["caption_zh"] for row in source if row["caption_source"] == "shape_analysis"}
    template_grams = [shingles(text, 6) for text in template_texts]

    def closeness(text):
        own = shingles(text, 6)
        return max((len(own & other) / max(1, len(own | other)) for other in template_grams), default=0.0)

    near_template = [(row["case_id"], round(closeness(row["caption_zh"]), 3), row["caption_zh"])
                     for row in captions if closeness(row["caption_zh"]) >= 0.34]

    kinds = {row["case_id"]: ("vortex" if row["source_pool"] == "manual_vortex_roi" else "nonvortex")
             for row in source}
    VORTEX_WORDS = ("亮臂", "螺旋", "内卷", "暗心", "收口", "绕", "卷")
    NONVORTEX_WORDS = ("平行", "交叉", "折", "断头", "重复", "没有", "无共同", "直穿", "各走各",
                       "看不到", "互不", "谈不上", "不呼应", "不成", "接不上")
    missing_vortex_tone = [row["case_id"] for row in captions
                           if kinds[row["case_id"]] == "vortex"
                           and not any(word in row["caption_zh"] for word in VORTEX_WORDS)]
    missing_nonvortex_tone = [row["case_id"] for row in captions
                              if kinds[row["case_id"]] == "nonvortex"
                              and not any(word in row["caption_zh"] for word in NONVORTEX_WORDS)]
    wrong_nonvortex = [row["case_id"] for row in captions
                       if kinds[row["case_id"]] == "nonvortex"
                       and any(word in row["caption_zh"] for word in ("螺旋臂", "内卷", "绕心"))]

    report = {
        "captions": len(captions),
        "coverage_missing": len(expected - set(index)),
        "coverage_extra": len(set(index) - expected),
        "length": {"min": min(lengths), "max": max(lengths),
                   "mean": round(sum(lengths) / len(lengths), 1),
                   "under_40": sum(1 for n in lengths if n < 40),
                   "over_110": sum(1 for n in lengths if n > 110)},
        "duplicate_texts": {text: count for text, count in exact.items() if count > 1},
        "sentences": dict(Counter(min(n, 4) for n in sentences)),
        "forbidden_hits": {word: sum(1 for text in texts if word in text) for word in FORBIDDEN},
        "shared_8grams": shared,
        "near_template_captions": len(near_template),
        "near_template_samples": near_template[:20],
        "tone": {
            "missing_vortex_tone": len(missing_vortex_tone),
            "missing_nonvortex_tone": len(missing_nonvortex_tone),
            "wrong_nonvortex": len(wrong_nonvortex),
            "missing_vortex_samples": missing_vortex_tone[:15],
            "missing_nonvortex_samples": missing_nonvortex_tone[:15],
            "wrong_nonvortex_samples": wrong_nonvortex[:15],
        },
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in
                      ("captions", "coverage_missing", "coverage_extra", "length", "sentences",
                       "shared_8grams", "near_template_captions", "tone")}, ensure_ascii=False, indent=1))
    print("duplicates:", len(report["duplicate_texts"]), "forbidden:", report["forbidden_hits"])


if __name__ == "__main__":
    main()
