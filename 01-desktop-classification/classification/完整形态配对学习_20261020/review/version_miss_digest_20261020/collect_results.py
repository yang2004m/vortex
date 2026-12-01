"""Read finalized predictions only; no model forward, optimization or threshold selection."""
import csv
import hashlib
import json
import math
import statistics
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

OUT = Path(__file__).resolve().parent
CURRENT = OUT.parents[1]
BASE = CURRENT.parent
SEEDS = (26, 42, 2026)
VERSIONS = [
    ("v1", "合成框预训练→真实微调224", "形态到极光定位桥梁_20261018", "box_pretrained", "cv"),
    ("v2", "合成几何预训练→真实微调224", "形态到极光定位桥梁_20261018", "geometry_pretrained", "cv"),
    ("v3", "几何回放224", "几何回放迁移对照_20261019", "geometry_replay", "oof"),
    ("v4", "几何回放448（原较好方案）", "高分辨率真实定位对照_20261019", "geometry_replay448", "oof"),
    ("v5", "真实图增强448", "真实形态泛化增强_20261019", "appearance_geometry_aug448", "oof"),
    ("v6", "完整路径配对448", "完整形态配对学习_20261020", "shape_pair448", "oof"),
]
SOURCES = {}


def entry(path):
    path = Path(path)
    b = path.read_bytes()
    return dict(path=str(path), bytes=len(b), sha256=hashlib.sha256(b).hexdigest())


def read(path):
    path = Path(path)
    SOURCES[str(path)] = entry(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    path = Path(path)
    SOURCES[str(path)] = entry(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    assert rows
    with (OUT / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(name, value):
    with (OUT / name).open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)


def coords(box):
    return [box[k] for k in ("x1", "y1", "x2", "y2")] if isinstance(box, dict) else box


def iou(a, b):
    a, b = coords(a), coords(b)
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = max(0., a[2] - a[0]) * max(0., a[3] - a[1]) + max(0., b[2] - b[0]) * max(0., b[3] - b[1]) - intersection
    return intersection / union if union else 0.


def center_inside(pred, gt):
    b = coords(pred)
    x, y = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    return gt[0] <= x <= gt[2] and gt[1] <= y <= gt[3]


def maximum_matching_count(preds, gts, threshold=.5):
    masks = {0}
    for p in preds:
        previous = list(masks)
        for mask in previous:
            for j, gt in enumerate(gts):
                if not mask & (1 << j) and iou(p, gt) > threshold:
                    masks.add(mask | (1 << j))
    return max(m.bit_count() for m in masks)


def metric(tp, fp, fn):
    return dict(tp=tp, fp=fp, fn=fn, precision=tp / (tp + fp) if tp + fp else 0.,
                recall=tp / (tp + fn), f1=2 * tp / (2 * tp + fp + fn))


def main():
    legacy = read(CURRENT / "data/legacy39.json")["records"]
    images = {r["id"]: dict(id=r["id"], file=Path(r["path"]).name, path=r["path"],
                  sha256=r["sha256"], width=r["width"], height=r["height"],
                  group_id=r["group_id"], fold=r["fold"], boxes=r["boxes"]) for r in legacy}
    assert len(images) == 39 and sum(len(r["boxes"]) for r in images.values()) == 45
    for image in images.values():
        e = entry(image["path"])
        assert e["sha256"] == image["sha256"]
        SOURCES[image["path"]] = e
    all_records, gt_rows, seed_rows, summaries, frequency_rows, iou_rows = [], [], [], [], [], []
    for vid, label, exp, arm, kind in VERSIONS:
        root = BASE / exp
        if kind == "cv":
            records = []
            for seed in SEEDS:
                rr = read(root / f"results/legacy39_cv/oof_seed_{seed}_{arm}.json")["records"]
                for r in rr:
                    r["seed"], r["fold"] = seed, r["held_out_fold"]
                records += rr
            ref = read_csv(root / "results/legacy39_cv/seed_metrics.csv")
        else:
            records = [r for r in read(root / "results/oof_records.json")["records"] if r["arm"] == arm]
            ref = read_csv(root / "results/seed_metrics.csv")
        assert len(records) == 117
        index = {(int(r["seed"]), r["id"]): r for r in records}
        assert len(index) == 117
        for seed in SEEDS:
            assert {r["id"] for r in records if int(r["seed"]) == seed} == set(images)
        counts = Counter()
        for r in records:
            im = images[r["id"]]
            gts, preds = r["ground_truth_boxes_native"], r["predictions_native"]
            raw = r["top10_candidates_before_threshold_and_nms_native"]
            assert int(r["fold"]) == im["fold"] and r["group_id"] == im["group_id"]
            assert len(gts) == len(im["boxes"])
            assert all(abs(x-y) < 1e-7 for a,b in zip(gts, im["boxes"]) for x,y in zip(a,b))
            assert r["image_sha256"] == im["sha256"]
            assert all(math.isfinite(v) for p in preds + raw for v in coords(p) + [p["score"]])
            assert all(p["score"] >= .3 for p in preds)
            assert maximum_matching_count(preds, gts) == r["tp"]
            matched = {m["gt_index"] for m in r["matches"]}
            assert len(matched) == r["tp"] == len(r["matches"])
            assert len({m["prediction_index"] for m in r["matches"]}) == r["tp"]
            assert sorted(set(range(len(gts))) - matched) == r["fn_gt_indices"]
            assert r["fn"] == len(r["fn_gt_indices"]) and r["fp"] == len(preds)-r["tp"]
            for m in r["matches"]:
                assert iou(preds[m["prediction_index"]], gts[m["gt_index"]]) > .5
                assert abs(iou(preds[m["prediction_index"]], gts[m["gt_index"]])-m["iou"]) < 1e-7
            for gi, gt in enumerate(gts):
                compatible = [p for p in raw if iou(p, gt) > .5]
                compatible_max = max((p["score"] for p in compatible), default=None)
                output_center = any(center_inside(p, gt) for p in preds)
                raw_center = any(center_inside(p, gt) for p in raw)
                category = ("detected" if gi in matched else "low_score_iou_compatible" if compatible and compatible_max < .3
                            else "competition_or_nms" if compatible else "no_iou_compatible_raw_top10")
                if category == "no_iou_compatible_raw_top10":
                    detail = "output_center_inside_but_iou_failed" if output_center else "raw_center_inside_but_iou_failed" if raw_center else "no_raw_center_or_iou_compatible"
                else:
                    detail = category
                counts[category] += 1
                gt_rows.append(dict(version=vid, label=label, seed=int(r["seed"]), fold=int(r["fold"]),
                    id=r["id"], file=im["file"], gt_index=gi, gt_number=gi+1,
                    missed=int(gi not in matched), category=category, detail=detail,
                    output_center_inside=int(output_center), raw_center_inside=int(raw_center),
                    raw_best_iou=max((iou(p, gt) for p in raw), default=0.),
                    iou_compatible_max_score=compatible_max, path=im["path"]))
            all_records.append(dict(version=vid, seed=int(r["seed"]), id=r["id"], fold=int(r["fold"]),
                predictions=preds, raw=raw, matches=r["matches"], fn_gt_indices=r["fn_gt_indices"],
                tp=r["tp"], fp=r["fp"], fn=r["fn"], final_sha256=r["final_sha256"], binding_sha256=r["binding_sha256"]))
        this_seed = []
        for seed in SEEDS:
            rr = [r for r in records if int(r["seed"]) == seed]
            met = metric(*(sum(r[k] for r in rr) for k in ("tp", "fp", "fn")))
            expected = next(x for x in ref if x["arm"] == arm and int(x["seed"]) == seed)
            assert all(abs(met[k]-float(expected[k])) < 1e-12 for k in met)
            row = dict(version=vid, label=label, seed=seed, **met, images_with_FN=sum(r["fn"]>0 for r in rr))
            this_seed.append(row)
            seed_rows.append(row)
            for threshold in (.1, .2, .3, .4, .5, .6, .7, .75, .8, .9):
                tp = sum(maximum_matching_count(r["predictions_native"], r["ground_truth_boxes_native"], threshold) for r in rr)
                fp = sum(len(r["predictions_native"]) for r in rr)-tp
                iou_rows.append(dict(version=vid, label=label, seed=seed, strict_iou=threshold, **metric(tp,fp,45-tp)))
        frequencies = []
        for ident, im in sorted(images.items(), key=lambda kv: kv[1]["file"]):
            for gi in range(len(im["boxes"])):
                rr = [r for r in gt_rows if r["version"] == vid and r["id"] == ident and r["gt_index"] == gi]
                miss_seeds = [r["seed"] for r in rr if r["missed"]]
                row = dict(version=vid, label=label, id=ident, file=im["file"], gt_number=gi+1,
                           missed_repeats=len(miss_seeds), miss_seeds="/".join(map(str,miss_seeds)),
                           seed26="FN" if 26 in miss_seeds else "TP", seed42="FN" if 42 in miss_seeds else "TP",
                           seed2026="FN" if 2026 in miss_seeds else "TP", path=im["path"])
                frequencies.append(row)
                frequency_rows.append(row)
        persistent = [r for r in frequencies if r["missed_repeats"] == 3]
        summaries.append(dict(version=vid, label=label, source_experiment=exp, arm=arm,
            mean_f1=statistics.mean(r["f1"] for r in this_seed), sample_sd_f1=statistics.stdev(r["f1"] for r in this_seed),
            mean_precision=statistics.mean(r["precision"] for r in this_seed), mean_recall=statistics.mean(r["recall"] for r in this_seed),
            tp_sum=sum(r["tp"] for r in this_seed), fp_sum=sum(r["fp"] for r in this_seed), fn_sum=sum(r["fn"] for r in this_seed),
            persistent_missed_targets=len(persistent), persistent_missed_images=len({r["id"] for r in persistent}),
            any_seed_missed_targets=sum(r["missed_repeats"]>0 for r in frequencies),
            any_seed_missed_images=len({r["id"] for r in frequencies if r["missed_repeats"]>0}),
            miss_categories=dict(counts)))
    assert len(all_records)==702 and len(gt_rows)==810 and len(frequency_rows)==270
    write_csv("version_summary.csv", [{k:v for k,v in x.items() if k != "miss_categories"} for x in summaries])
    write_csv("version_seed_metrics.csv", seed_rows)
    write_csv("gt_by_seed.csv", gt_rows)
    write_csv("gt_miss_frequency.csv", frequency_rows)
    write_csv("iou_series.csv", iou_rows)
    write_json("comparison_data.json", dict(created_utc=datetime.now(timezone.utc).isoformat(),
        scope="39 historical images /45 provided GT /28 date groups; 3 shared-source fine-tuning repeats per version; internal exploratory OOF, not new-event validation.",
        primary=dict(score=.3, nms=.3, strict_iou=.5, seeds=SEEDS, f1="Per seed pooled2TP/(2TP+FP+FN), then arithmetic mean across3fine-tuning repeats"),
        summaries=summaries, seeds=seed_rows, images=images, records=all_records, gt_rows=gt_rows, frequencies=frequency_rows))
    write_json("source_binding.json", dict(created_utc=datetime.now(timezone.utc).isoformat(), script=entry(__file__),
        inputs=list(SOURCES.values()), model_forwards=0, optimizer_updates=0, original_files_modified=0,
        audit="Read-only recomputation of 702 prediction-record count matchings and original canonical FN identity; all18 seed metrics exactly matched source CSV. All39 image SHA matched. IoU tolerance uses identical predictions; no threshold selection."))
    print(json.dumps({"summaries":summaries,"best_persistent_misses":[r for r in frequency_rows if r["version"]=="v4" and r["missed_repeats"]==3]},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
