"""Freeze conservative AI visual scene reviews; do not change any dataset labels.

The reviews come from actual contact-sheet inspection, not image-statistic cutoffs.
This script only writes inside supplement/labels and supplement/review.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SUPPLEMENT = ROOT / "补充实验_任务1_2_4_5"
REVIEW = SUPPLEMENT / "review"
LABELS = SUPPLEMENT / "labels"
REVIEW_DATE = "2026-10-14"

# Independent visual_recheck inspected all five localization contact sheets.
# experiment_audit then also inspected all five sheets before freezing these rows.
LOC_REVIEW = """1|false|true|框内亮而清晰的卷曲结构可辨；框外有多条明亮长弧。
2|true|true|框内局部结构模糊；框外左右延伸的弧更明显。
3|false|true|框内亮钩形卷曲清楚；框外左侧有长亮弧。
4|true|true|小框内卷曲纹理不清；右侧长亮弧明显竞争。
5|true|uncertain|框内低对比且模糊；框外延伸弧的亮度竞争程度不确定。
6|true|true|多个框内主要为模糊亮斑或条纹；框外横向长弧较强。
7|true|false|框内卷曲低对比；顶部细直线属卫星线，其他框外弧不够强。
8|uncertain|true|框内有层状弯折但清晰度判断有限；左侧长弧明亮。
9|false|true|框内小卷曲较清楚；右侧斜向长亮弧突出。
10|true|true|框内纹理散而模糊；框外左侧及右上弧明显。
11|true|true|框内局部纹理较弱；右侧明亮延伸弧竞争明显。
12|false|true|框内亮卷曲可辨；右侧长亮弧突出。
13|true|false|框内小目标低对比且难辨卷曲；框外未见足够明亮竞争长弧。
14|uncertain|true|小框内可见弯折但卷曲辨识有限；框外有长而亮斜弧。
15|true|false|大框内为低对比弥散纹理；框外弧也较弥散。
16|uncertain|true|小框内亮但结构模糊；框外多条明亮长弧突出。
17|false|true|框内明显亮卷曲清楚；右侧长弧竞争明显。
18|false|true|框内小卷曲清楚；横向延伸弧在框外仍较亮。
19|uncertain|true|两个目标清晰度不同；框外横向亮弧明显。
20|false|true|框内明显折返卷曲可辨；左侧亮弧竞争明显。
21|false|true|框内亮卷曲形状可辨；左侧长亮弧突出。
22|uncertain|true|框内亮但卷曲较模糊；右上及左下长弧明显。
23|false|uncertain|框内弯曲结构清楚；左侧延伸弧的竞争强度难判断。
24|true|true|框内弱而模糊；左侧延伸弧更亮且明显。
25|true|false|两个框内均缺乏清晰卷曲信号；框外没有明亮竞争长弧。
26|false|true|框内细条纹弯曲结构较清楚；左下长亮带较强。
27|false|uncertain|框内亮钩形局部可辨；右侧延伸带弥散、竞争强度不确定。
28|false|true|框内卷曲纹理明显；框外左右长弧较亮。
29|true|true|框内局部卷曲模糊；右侧长弧显著更亮。
30|uncertain|true|左框卷曲清楚而右框较弱；框外长亮弧明显。
31|true|false|框内主要为模糊条纹；框外没有足够强亮长弧。
32|false|true|框内亮钩形结构清楚；下方长弧较亮并竞争。
33|true|true|框内弥散亮斑且卷曲不清；右侧长弧更明显。
34|uncertain|true|左框较模糊、右框较清楚；框外右侧多条亮弧突出。
35|false|true|框内局部亮卷曲可辨；框外上方及右侧亮弧较强。
36|uncertain|uncertain|框内局部亮但卷曲细节有限；框外右侧弧竞争程度不明确。
37|true|false|框内局部信号极弱且卷曲难辨；框外横向带也较弱。
38|true|false|框内局部低对比且模糊；框外未见明亮竞争长弧。
39|uncertain|true|框内局部较亮但卷曲辨识有限；左侧延伸亮弧明显。"""

# Pages 1-5 (indices 1-60): experiment_audit inspected actual sheets.
NEG_FIRST = """1|true|多条明亮延伸弧带穿过画面。
2|true|连贯的强亮斜向长弧主导。
3|true|中部及下部有明显连贯亮弧。
4|true|中部延伸亮弧明显；保留原类别，未重新判断有无涡旋。
5|true|中央横向连续宽亮弧主导。
6|true|上半部宽亮弧连续可辨。
7|true|下半部多条强亮斜向长弧连贯。
8|true|上下两组宽亮弧清楚。
9|true|虽有边缘亮点，中央宽亮弧仍连续可辨。
10|false|亮点及较弱弥散带为主，未见足够强亮长弧。
11|true|中央斜向长亮弧清楚连贯。
12|true|下半部弯曲长亮带连续可辨。
13|uncertain|局部及边缘亮带较短，强弧主导程度不明确。
14|false|主要为较暗弥散条纹，未满足强弧判据。
15|true|中央横向细长亮弧明显主导。
16|uncertain|中央细带偏弱、较模糊，强弧程度不明确。
17|true|左侧到右侧连贯宽亮弧突出。
18|true|中央垂直长亮弧清楚；点线状干扰不作为弧。
19|true|横向曲带连贯且局部明显明亮。
20|true|中央斜向宽亮弧连贯。
21|true|贯穿下半部的亮弧清楚。
22|uncertain|主要为局部紧凑亮结构，主导长弧范围有限。
23|uncertain|局部复杂卷曲亮结构较多，连贯主导长弧不明确。
24|uncertain|带状结构较弱、断续，强弧程度不明确。
25|uncertain|横向弧存在但较细、模糊，强度判断有限。
26|true|上半部多条宽强亮弧连续可辨。
27|true|上半部弯曲长亮带清楚。
28|false|弧带偏暗，亮点不计为强弧。
29|true|上侧至右侧连续弯曲强亮带主导。
30|true|宽长斜向亮弧连续且突出。
31|true|中央到右下连续明亮弧带。
32|true|长而明亮的双斜向弧带占主导。
33|uncertain|窄弧可见但亮度和清晰度不足以确定强弧。
34|false|画面较暗，未见足够强亮连续长弧。
35|uncertain|横向细弧可见但较弱、断续。
36|true|多条明亮连续长弧明显主导。
37|true|上下两组长亮弧清楚。
38|false|画面偏暗，最亮处为点状干扰，未满足强弧判据。
39|false|带状结构极弱，未满足强弧判据。
40|uncertain|上半部弧较弥散，连续清晰度有限。
41|true|中央连贯横向细长亮弧可辨。
42|uncertain|全图弥散亮度较高，中央带清晰度有限。
43|true|长弯曲亮弧可辨；下部亮点未计入。
44|false|弧带较暗，未见明显主导的强亮长弧。
45|true|左侧到下侧宽亮弧连续。
46|true|下半部明亮连贯弧带主导。
47|false|暗弥散带为主，未满足强弧判据。
48|true|上下弯曲亮带连贯可辨。
49|true|中央到右侧宽强亮弧突出。
50|true|中央长而宽亮的弯曲弧带突出。
51|true|中部横向长亮带连贯。
52|true|下半部宽弯曲亮弧连续可辨。
53|true|中央明亮弧带横向延伸明显。
54|uncertain|亮度集中于局部斑块，连续主导长弧不明确。
55|false|弧带偏弱，细直卫星线不计为弧背景。
56|true|中央宽斜向强亮弧清楚连贯。
57|true|中央横向明亮弧带连续可辨。
58|true|长而连贯的斜向亮弧主导。
59|true|虽有高亮背景，仍有中央连续主导长亮弧。
60|true|下侧弯曲长亮弧明显，顶部弥散亮度不作为依据。"""

# Pages 6-10 (indices 61-120): independent visual_recheck inspected actual sheets.
NEG_SECOND = """63|true|下半部明亮连贯长弧可辨；顶部细直卫星线未计入。
65|true|上半部有主导且较清晰的横向长弧。
66|true|左侧到中部连贯弯曲亮带突出。
68|true|多条明亮连贯斜向弧带占主导。
69|true|上下两组长亮弧清楚，亮度集中于弧带。
70|true|贯穿画面的宽斜向亮弧清楚。
71|true|上半部宽亮弧长且连贯。
74|true|下半部主导宽亮弧清楚连贯。
76|true|多条强亮弧带形态清晰且占主导。
79|true|中部横向强亮带与下方弧带连贯可辨。
81|true|宽亮弧贯穿下半部并明显主导。
83|true|中央强亮弧曲线连贯而清楚。
86|true|长而清晰的双斜向亮弧显著。
88|true|中部到右缘的连贯亮弧明显主导。
89|true|上中部明亮横向长弧与下方弧带可辨。
90|true|左下到右下明亮连贯弧带清晰。
95|true|左下到右上的主导长弧连续、形态明确。
96|true|宽而明亮的斜向长弧明显主导。
97|true|中央横向长亮弧连贯，区别于全图弥散亮度。
99|true|中央斜向长亮弧清晰且主导。
100|true|上下两组宽亮弧带清晰连贯。
102|true|多条细长斜弧连续可辨，中央弧亮度较强。
106|true|下左到右上宽长亮弧清晰突出。
108|true|中央弯曲亮带连续、主导清楚。
109|true|长斜向弧带清晰且明显明亮。
110|true|左下与右上的亮结构由连续弧带相连且占主导。
113|true|下半部宽亮弧轮廓清楚且连续。
117|true|中央明亮斜向长弧清楚可辨。
118|true|虽背景较亮，仍有明显独立主导的斜向长亮弧。
119|true|虽背景较亮，主导长亮弧结构仍清晰。
120|true|下半部有连续明亮弯曲弧带，非仅全图亮。
67|uncertain|中央亮曲带较短且存在局部卷曲，是否构成主导长弧不确定。
75|uncertain|斜向延伸结构明显但较弥散，弧带连贯清晰度有限。
77|uncertain|下部弧带可见但亮度较弱、局部断续。
78|uncertain|孤立弧形亮带可辨，但强度及连续范围有限。
80|uncertain|中央弧较弱，最强亮带贴近圆周，需排除边缘效应。
82|uncertain|中央长弧存在但较模糊，强弧标准是否满足不确定。
87|uncertain|最亮曲带贴近下侧圆周，主导性与边缘效应难区分。
91|uncertain|斜向长弧可见但亮度和清晰度不足以确定强弧。
101|uncertain|亮度集中于中央局部弯曲结构，主导连贯长弧程度不确定。
105|uncertain|下侧亮弧局部突出但较断续且贴近边缘。
107|uncertain|中央弧细而偏弱，是否属于强弧不确定。
112|uncertain|亮斑间有带状结构，但连续性与主导性有限。"""


def parse_reviews(text, fields):
    output = {}
    for line in text.splitlines():
        parts = line.split("|", len(fields))
        output[int(parts[0])] = dict(zip(fields, parts[1:]))
    return output


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def case_id(path):
    return hashlib.sha256(str(Path(path).resolve()).encode("utf-8")).hexdigest()[:16]


def main():
    LABELS.mkdir(exist_ok=True)
    loc_index = json.loads((REVIEW / "loc39_review_index.json").read_text(encoding="utf-8"))
    neg_index = json.loads((REVIEW / "val0_screen_index.json").read_text(encoding="utf-8"))
    loc_review = parse_reviews(LOC_REVIEW, ("weak_vortex", "strong_arc_background", "notes"))
    assert set(loc_review) == set(range(1, 40))
    assert len(loc_index) == 39 and len(neg_index) == 120
    loc_rows = []
    for row in loc_index:
        i = row["index"]
        assert Path(row["path"]).is_file()
        loc_rows.append({
            "index": i, "id": case_id(row["path"]), "split": "localization",
            "filename": row["filename"], "path": str(Path(row["path"]).resolve()),
            "gt_box_count": len(row["boxes"]), **loc_review[i],
            "reviewed": "1", "reviewer": "AI_visual_recheck_and_experiment_audit",
            "review_type": "AI_visual_screening_not_expert_annotation",
            "review_date": REVIEW_DATE, "contact_sheet": f"loc39_review_page{(i-1)//9+1:02d}.jpg",
        })
    reviews = parse_reviews(NEG_FIRST, ("strong_arc_background", "notes"))
    reviews.update(parse_reviews(NEG_SECOND, ("strong_arc_background", "notes")))
    for i in (62, 64, 72, 73, 84, 85, 92, 93, 94, 98, 103, 104, 114, 115, 116):
        reviews[i] = {"strong_arc_background": "false", "notes": "未满足保守的明亮、连贯、主导长弧判据；未纳入强弧候选。"}
    for i in (61, 111):
        reviews[i] = {"strong_arc_background": "uncertain", "notes": "当前调整后val已为class1，排除负样本；不据此重新判断场景。"}
    assert set(reviews) == set(range(1, 121))
    neg_rows = []
    for row in neg_index:
        i, name = row["index"], row["filename"]
        c0 = ROOT / "data" / "Aurora-tscam调整后" / "val" / "0" / name
        c1 = ROOT / "data" / "Aurora-tscam调整后" / "val" / "1" / name
        assert c0.is_file() != c1.is_file(), name
        label = 0 if c0.is_file() else 1
        path = c0 if label == 0 else c1
        arc = reviews[i]["strong_arc_background"]
        neg_rows.append({
            "index": i, "id": case_id(path), "split": "classification", "filename": name,
            "path": str(path.resolve()), "class_label": label, "source_class_label": 0,
            "base_name": row["base_name"], "year": int(row["base_name"][1:5]),
            "strong_arc_background": arc, "eligible_negative": str(label == 0 and arc == "true").lower(),
            "selected_for_evaluation": "false", "selection_reason": "",
            "notes": reviews[i]["notes"], "reviewed": "1",
            "reviewer": "AI_experiment_audit" if i <= 60 else "AI_visual_recheck",
            "review_type": "AI_visual_screening_not_expert_annotation", "review_date": REVIEW_DATE,
            "contact_sheet": f"val0_screen_page{(i-1)//12+1:02d}.jpg",
            "original_review_path": row["path"],
        })
    by_year = Counter()
    for row in neg_rows:
        if row["eligible_negative"] != "true":
            row["selection_reason"] = "excluded_current_class1" if row["class_label"] else "excluded_false_or_uncertain_scene"
            continue
        year = row["year"]
        if by_year[year] < 6:
            row["selected_for_evaluation"] = "true"
            row["selection_reason"] = "first_up_to_6_eligible_by_review_index_per_filename_year"
            by_year[year] += 1
        else:
            row["selection_reason"] = "not_selected_year_cap_6"
    selected = [r for r in neg_rows if r["selected_for_evaluation"] == "true"]
    assert len(selected) == 40 and len({r["base_name"] for r in selected}) == 40
    assert all(r["class_label"] == 0 and Path(r["path"]).parent.name == "0" for r in selected)
    write_csv(LABELS / "scene_labels_loc39.csv", loc_rows)
    write_csv(REVIEW / "val0_scene_screening.csv", neg_rows)
    write_csv(LABELS / "strong_arc_negatives.csv", selected)
    difficulty_rows = []
    for row in loc_rows + selected:
        weak = row.get("weak_vortex", "uncertain")
        strong = row["strong_arc_background"]
        difficulty_rows.append({
            "id": row["id"], "split": row["split"], "filename": row["filename"], "path": row["path"],
            "weak_vortex": {"true": "1", "false": "0", "uncertain": ""}[weak],
            "strong_arc_background": {"true": "1", "false": "0", "uncertain": ""}[strong],
            "reviewed": "1", "reviewer": row["reviewer"],
            "notes": "AI视觉筛选，非专家标注。" + row["notes"],
            "weak_vortex_tristate": weak, "strong_arc_background_tristate": strong,
            "review_type": row["review_type"], "review_date": REVIEW_DATE,
        })
    assert len({(r["id"], r["split"]) for r in difficulty_rows}) == 79
    write_csv(LABELS / "difficulty_manifest_ai.csv", difficulty_rows)
    summary = {
        "review_date": REVIEW_DATE, "review_type": "AI_visual_screening_not_expert_annotation",
        "localization_image_count": len(loc_rows), "localization_gt_count": sum(r["gt_box_count"] for r in loc_rows),
        "weak_vortex_counts": dict(Counter(r["weak_vortex"] for r in loc_rows)),
        "strong_arc_background_loc_counts": dict(Counter(r["strong_arc_background"] for r in loc_rows)),
        "negative_screened_count": len(neg_rows), "eligible_strong_arc_class0_count": sum(r["eligible_negative"] == "true" for r in neg_rows),
        "excluded_adjusted_class1_indices": [r["index"] for r in neg_rows if r["class_label"] == 1],
        "selected_negative_count": len(selected), "selected_negative_year_counts": dict(sorted(by_year.items())),
        "difficulty_manifest_rows": len(difficulty_rows), "selection_uses_model_predictions": False,
        "dataset_or_source_model_modified": False, "training_or_inference_run_by_this_script": False,
        "limitations": ["AI scene labels, not expert physical vortex/arc ground truth", "existing legacy split retained; no independence claim", "image-level weak labels; mixed multi-target cases uncertain", "negative means retained adjusted val/0 class only; no new no-vortex certification"],
    }
    (REVIEW / "scene_label_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
