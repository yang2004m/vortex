"""CPU-only supplementary audit. Never imports the training scorer or runs a model."""
import collections
import csv
import datetime
import hashlib
import json
import math
import pathlib

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "review"
EXPECTED = "d97ad16e689f00a4c6b92448c37eb0e26b8893cd5be0c873a27f4eee1aabc8ab"


def sha(p):
    h = hashlib.sha256()
    with pathlib.Path(p).open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def read(rel):
    return json.loads((ROOT / rel).read_text(encoding="utf-8-sig"))


def write(name, obj):
    with (OUT / name).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)


def csv_out(name, rows):
    with (OUT / name).open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def overlaps(gt, pred):
    a = np.asarray(gt, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(pred, dtype=np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(br - tl, 0).prod(axis=2)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def score(gt, pred):
    matrix = overlaps(gt, pred)
    pairs = sorted(((float(matrix[g, p]), g, p) for g in range(len(gt)) for p in range(len(pred))), reverse=True)
    gs, ps = set(), set()
    for value, g, p in pairs:
        if value > .5 and g not in gs and p not in ps:
            gs.add(g)
            ps.add(p)
    hit = bool(matrix.size and matrix.max() > .5)
    return dict(tp=len(gs), fp=len(pred)-len(gs), fn=len(gt)-len(gs), any_tp=int(hit),
                any_fp=int(not hit and bool(pred)), any_fn=int(not hit),
                gt_count=len(gt), pred_count=len(pred))


def aggregate(rows):
    result = {}
    for group in ("all", "single", "multi", "negative"):
        selected = [r for r in rows if group == "all" or
                    (group == "single" and r["gt_count"] == 1) or
                    (group == "multi" and r["gt_count"] > 1) or
                    (group == "negative" and r["gt_count"] == 0)]
        tp, fp, fn = (sum(r[k] for r in selected) for k in ("tp", "fp", "fn"))
        hits, afp, afn = (sum(r[k] for r in selected) for k in ("any_tp", "any_fp", "any_fn"))
        den = 2*tp+fp+fn
        # Only multi-target any-hit F1 is a reported endpoint. Never pool it with box F1.
        any_den = 2*hits+afp+afn
        result[group] = dict(images=len(selected), tp=tp, fp=fp, fn=fn,
                             f1=2*tp/den if den else 0, hits=hits,
                             multi_any_f1=(2*hits/any_den if any_den else 0) if group == "multi" else None,
                             fp_per_image=fp/len(selected) if selected else None)
    return result


def close(a, b):
    assert math.isfinite(float(a)) and abs(a-b) < 1e-11, (a, b)


def validate(records, stored, labels):
    assert len(records) == len(labels) == 46
    assert len({r["id"] for r in records}) == 46
    assert set(r["id"] for r in records) == set(labels)
    recalculated = []
    for r in records:
        rec = labels[r["id"]]
        assert len(r["boxes"]) == len(r["scores"])
        for box, conf in zip(r["boxes"], r["scores"]):
            assert np.isfinite(box).all() and math.isfinite(conf) and .5 <= conf <= 1
            assert 0 <= box[0] < box[2] <= rec["width"]+.001
            assert 0 <= box[1] < box[3] <= rec["height"]+.001
        sc = score(rec["boxes"], r["boxes"])
        assert all(r[k] == v for k, v in sc.items()), r["id"]
        recalculated.append(dict(id=r["id"], **sc))
    calculated = aggregate(recalculated)
    for group, values in calculated.items():
        for k in ("images", "tp", "fp", "fn", "hits"):
            assert values[k] == stored[group][k], (group, k)
        close(values["f1"], stored[group]["f1"])
        close(values["fp_per_image"], stored[group]["fp_per_image"])
    close(calculated["multi"]["multi_any_f1"], stored["multi"]["any_f1"])
    return calculated, recalculated


def summary_row(regime, method, condition, m):
    return dict(regime=regime, method=method, condition=condition, all_F1=m["all"]["f1"],
                TP=m["all"]["tp"], FP=m["all"]["fp"], FN=m["all"]["fn"],
                single_F1=m["single"]["f1"], multi_box_F1=m["multi"]["f1"],
                multi_any_F1=m["multi"]["multi_any_f1"], multi_hit_images=m["multi"]["hits"],
                negative_FP=m["negative"]["fp"], negative_FP_per_image=m["negative"]["fp_per_image"])


def main():
    torch.set_num_threads(2)
    assert sha(ROOT / "binding.json") == EXPECTED
    initial = read("review/numeric_audit.json")
    assert initial["state"] == "PASS" and initial["binding_sha256"] == EXPECTED
    for name in ("supervisor_exit", "worker_exit", "audit_exit"):
        assert read(f"review/{name}.json")["exit_code"] == 0
    # Boundaries: exact .5 is a miss, duplicates are FP, extra multi predictions do not hurt any-hit F1.
    assert score([[0, 0, 2, 2]], [[0, 0, 1, 2]])["tp"] == 0
    assert score([[0, 0, 2, 2]], [[0, 0, 2, 2]]*2)["fp"] == 1
    assert score([[0, 0, 2, 2], [3, 3, 5, 5]], [[0, 0, 2, 2], [8, 8, 9, 9]])["any_fp"] == 0
    assert score([], [ [0, 0, 1, 1] ])["fp"] == 1
    dev = read("data/development_labels.json")["records"]
    labels = {r["id"]: r for r in dev}
    train = read("data/train_full.json")["records"]
    assert len(train) == 275 and len(labels) == 46
    assert not set(r["id"] for r in train) & set(labels)
    assert not set(d for r in train for d in r["dates"]) & set(d for r in dev for d in r["dates"])
    for r in train+dev:
        assert sha(r["path"]) == r["sha256"]
    events = [json.loads(line) for line in (ROOT / "results/events.jsonl").read_text(encoding="utf-8").splitlines()]
    epochs = {(e["regime"], e["epoch"]): e for e in events if e["kind"] == "detector_epoch"}
    looks = {(e["regime"], e["epoch"]): e for e in events if e["kind"] == "detector_development"}
    done = [e for e in events if e["kind"] == "update_complete"]
    sources = ["binding.json", "protocol.json", "code/audit.py", "code/study.py", "code/common.py",
               "data/development_labels.json", "data/train_full.json", "data/train_few.json", "results/events.jsonl",
               "review/numeric_audit.json", "results/engineering_decision.json"]
    curves, proposal_rows, comparison, per_image, coordinates, missed, scored_fp = [], [], [], [], [], [], []
    selected_data, recalls = {}, {}

    def append_predictions(records, regime, method, condition, epoch):
        for r in records:
            rec = labels[r["id"]]
            per_image.append(dict(regime=regime, method=method, condition=condition, epoch=epoch,
                                  id=r["id"], filename=rec["filename"], group_id=rec["group_id"],
                                  **score(rec["boxes"], r["boxes"]),
                                  gt_boxes_json=json.dumps(rec["boxes"]), pred_boxes_json=json.dumps(r["boxes"]),
                                  scores_json=json.dumps(r["scores"])))
            if r["fn"]:
                missed.append(per_image[-1])
            if r["fp"]:
                scored_fp.append(per_image[-1])
            for i, box in enumerate(rec["boxes"]):
                coordinates.append(dict(regime=regime, method=method, condition=condition, epoch=epoch,
                                        id=r["id"], kind="ground_truth", box_index=i,
                                        x1=box[0], y1=box[1], x2=box[2], y2=box[3], score=""))
            for i, (box, conf) in enumerate(zip(r["boxes"], r["scores"])):
                coordinates.append(dict(regime=regime, method=method, condition=condition, epoch=epoch,
                                        id=r["id"], kind="prediction", box_index=i,
                                        x1=box[0], y1=box[1], x2=box[2], y2=box[3], score=conf))

    for regime in ("few", "full"):
        evaluations = []
        for epoch in (4, 8, 12, 16, 20, 24):
            rel = f"results/detector_predictions/{regime}_epoch{epoch:02}.json"
            data = read(rel)
            sources.append(rel)
            metrics, _ = validate(data["records"], data["metrics"], labels)
            close(data["development_loss"], looks[regime, epoch]["development_loss"])
            close(metrics["all"]["f1"], looks[regime, epoch]["all_F1"])
            e = epochs[regime, epoch]
            ep_done = [x for x in done if x.get("component") == "detector" and x["regime"] == regime
                       and e["step"]-math.ceil((50 if regime == "few" else 275)/4) < x["step"] <= e["step"]]
            close(float(np.mean([x["loss"] for x in ep_done])), e["loss"])
            curves.append(dict(regime=regime, epoch=epoch, completed_steps=e["step"],
                               training_epoch_mean_loss=e["loss"], development_loss_stored=data["development_loss"],
                               **{k:v for k,v in summary_row(regime, "raw_detector", "none", metrics).items() if k not in ("regime", "method", "condition")}))
            evaluations.append((epoch, data))
        chosen_epoch, chosen_data = max(evaluations, key=lambda x: (x[1]["metrics"]["all"]["f1"], -x[0]))
        selection = read(f"results/{regime}_detector_selection.json")
        sources.append(f"results/{regime}_detector_selection.json")
        assert selection["epoch"] == chosen_epoch
        assert selection["metrics"] == chosen_data["metrics"]
        assert sha(ROOT / selection["path"]) == selection["sha256"]
        sources.append(selection["path"])
        close(selection["development_loss"], chosen_data["development_loss"])
        chosen_metrics, _ = validate(chosen_data["records"], chosen_data["metrics"], labels)
        comparison.append(summary_row(regime, "raw_detector", "none", chosen_metrics))
        append_predictions(chosen_data["records"], regime, "raw_detector", "none", chosen_epoch)
        selected_data[regime] = dict(selection=selection, records=chosen_data["records"], metrics=chosen_metrics)
        receipt = read(f"results/{regime}_feature_receipt.json")
        cachepath = ROOT / receipt["path"]
        assert sha(cachepath) == receipt["sha256"]
        sources += [f"results/{regime}_feature_receipt.json", str(cachepath.relative_to(ROOT))]
        cache = torch.load(cachepath, map_location="cpu", weights_only=False)
        assert set(k for k,v in cache.items() if v["split"] == "development") == set(labels)
        hits, count = 0, 0
        for id_, rec in labels.items():
            item = cache[id_]
            assert not item["ground_truth_training_candidates_added"]
            boxes = item["boxes"].numpy()
            assert len(boxes) == item["original_proposals"] <= 40
            matrix = overlaps(rec["boxes"], boxes)
            maxima = matrix.max(axis=1) if len(boxes) else np.zeros(len(rec["boxes"]))
            mask = maxima > .5
            hits += int(mask.sum()); count += len(mask)
            for i, (overlap, hit) in enumerate(zip(maxima, mask)):
                proposal_rows.append(dict(regime=regime, id=id_, filename=rec["filename"],
                                          target_index=i, max_proposal_IoU=float(overlap), hit_strict_gt_05=bool(hit),
                                          proposals=len(boxes)))
        assert hits == receipt["development_proposal_hits"] and count == receipt["development_targets"] == 48
        close(hits/count, receipt["development_proposal_recall"])
        assert receipt["knowledge_stage_allowed"] == (hits/count >= .75)
        recalls[regime] = dict(targets=count, hits=hits, recall=hits/count,
                               knowledge_stage_allowed=receipt["knowledge_stage_allowed"])
        for method in ("M0_visual", "M1_fusion", "M2_selective"):
            rel = f"results/head_predictions/{regime}_{method}.json"
            current = [e for e in done if e.get("component") == "head" and e.get("regime") == regime and e.get("method") == method]
            if not receipt["knowledge_stage_allowed"]:
                assert not current and not (ROOT/rel).exists()
                continue
            assert len(current) == 400
            data = read(rel)
            sources.append(rel)
            assert set(data["conditions"]) == {"none", "related", "unrelated", "wrong_brightness", "paraphrase", "wrong_count_heldout"}
            for condition, output in data["conditions"].items():
                metrics, _ = validate(output["records"], output["metrics"], labels)
                comparison.append(summary_row(regime, method, condition, metrics))
                append_predictions(output["records"], regime, method, condition, 0)
        del cache
    # Quantify endpoint prediction and confidence sensitivity, not just equal aggregate F1.
    sensitivity = []
    for method in ("M0_visual", "M1_fusion", "M2_selective"):
        conds = read(f"results/head_predictions/full_{method}.json")["conditions"]
        base = {r["id"]: r for r in conds["none"]["records"]}
        for condition, output in conds.items():
            box_changed = sum(r["boxes"] != base[r["id"]]["boxes"] for r in output["records"])
            score_changes = [abs(a-b) for r in output["records"] for a,b in zip(r["scores"], base[r["id"]]["scores"])
                             if r["boxes"] == base[r["id"]]["boxes"]]
            sensitivity.append(dict(method=method, condition=condition, images_boxes_changed_vs_none=box_changed,
                                    max_score_difference_on_identical_boxes=max(score_changes, default=0),
                                    score_comparison_scope="identical box lists only; does not include discarded candidates"))
    csv_out("detector_learning_curve.csv", curves)
    csv_out("proposal_recall.csv", proposal_rows)
    csv_out("combined_comparison.csv", comparison)
    csv_out("per_image_predictions.csv", per_image)
    csv_out("original_coordinates.csv", coordinates)
    csv_out("missed_images.csv", missed)
    csv_out("scored_false_positive_images.csv", scored_fp)
    csv_out("text_sensitivity.csv", sensitivity)
    write("selected_baselines.json", selected_data)
    write("supplement_input_manifest.json", dict(files=[dict(path=s, sha256=sha(ROOT/s)) for s in sorted(set(sources))]))
    write("baseline_numeric_audit.json", dict(state="PASS", time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
          source_binding_sha256=EXPECTED, audit_source_sha256=sha(__file__),
          detector_prediction_records=12*46, head_prediction_records=3*6*46,
          source_images_sha_verified=321, date_exclusion_checked=True,
          all_group_metrics_numpy_matched=True, strict_boundary_fixtures_passed=4,
          selection_earliest_max_verified=True, proposal_recall=recalls,
          evaluation_GT_injection_flags_false=True, evaluation_cache_proposals_max=40,
          no_model_forward=True, optimizer_updates=0, generations=0,
          loss_check="Stored aggregate cross-checked against journal; training epoch means recomputed. Per-image development loss/logits were not saved; development loss was not independently recomputed.",
          original_audit_preserved=True, same_author_local_audit=True, independent_reviewer=False,
          unused_metric_note="all.any_f1 from the original scorer is not an endpoint; only multi.any_f1 is used."))
    print(json.dumps(dict(state="PASS", detector_records=552, head_records=828, proposal_recall=recalls)))


if __name__ == "__main__":
    main()
