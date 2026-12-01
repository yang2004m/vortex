"""Pure arithmetic counterexamples for cross-domain transfer assumptions. No data/model calls."""
from __future__ import annotations
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def f1(tp, pred, gold):
    assert 0 <= tp <= min(pred, gold)
    assert pred + gold > 0
    return 2 * tp / (pred + gold)


def main():
    # Nested prediction sets need not make detection F1 monotone.
    ranks = [{"score": .9, "correct_distinct_target": True},
             {"score": .8, "correct_distinct_target": False},
             {"score": .7, "correct_distinct_target": True}]
    threshold_rows = []
    for threshold in [.85, .75, .65]:
        selected = [r for r in ranks if r["score"] >= threshold]
        tp = sum(r["correct_distinct_target"] for r in selected)
        threshold_rows.append({"threshold": threshold, "T": tp, "P": len(selected), "G": 2,
                               "F1": f1(tp, len(selected), 2)})
    assert threshold_rows[1]["F1"] < threshold_rows[0]["F1"] < threshold_rows[2]["F1"]

    # Same average frame loss, sharply different pooled-object micro metric.
    case_a = [{"T": 100, "P": 100, "G": 100}, {"T": 0, "P": 1, "G": 1}]
    case_b = [{"T": 0, "P": 100, "G": 100}, {"T": 1, "P": 1, "G": 1}]
    aggregates = []
    for name, frames in [("many-target frame correct", case_a), ("single-target frame correct", case_b)]:
        mean = sum(f1(r["T"], r["P"], r["G"]) for r in frames) / len(frames)
        micro = f1(sum(r["T"] for r in frames), sum(r["P"] for r in frames), sum(r["G"] for r in frames))
        aggregates.append({"case": name, "frames": frames, "mean_frame_F1": mean, "pooled_micro_F1": micro})
    assert aggregates[0]["mean_frame_F1"] == aggregates[1]["mean_frame_F1"] == .5
    assert aggregates[0]["pooled_micro_F1"] > .99 and aggregates[1]["pooled_micro_F1"] < .01

    # Partial observed labels do not identify truth of unmatched predictions.
    partial_worlds = [
        {"world": "unmatched prediction is false; observed target is sole real target", "T": 0, "P": 1, "G": 1},
        {"world": "unmatched prediction matches a second unrecorded real target", "T": 1, "P": 1, "G": 2},
    ]
    for world in partial_worlds:
        world["full_reference_F1"] = f1(world["T"], world["P"], world["G"])
    assert partial_worlds[0]["full_reference_F1"] == 0
    assert math.isclose(partial_worlds[1]["full_reference_F1"], 2/3)

    # A learned admissible-action objective can collapse if unknown is always approved.
    sets = [{"refine", "uncertain"}, {"expand", "uncertain"}, {"unsupported", "uncertain"}]
    probabilities = {"refine": 0., "expand": 0., "unsupported": 0., "uncertain": 1.}
    losses = [-math.log(sum(probabilities[a] for a in approved)) for approved in sets]
    assert all(loss == 0 for loss in losses)

    # Equal tokens per record does not mean equal probability that all records are represented.
    n, alpha = 5, .2
    adaptive = [1., 0., 0., 0., 0.]
    mixture = [alpha/n + (1-alpha)*p for p in adaptive]
    assert math.isclose(sum(mixture), 1.) and min(mixture) == .04
    max_uniform_target_weight = max((1/n)/p for p in mixture)
    assert math.isclose(max_uniform_target_weight, 5.)

    result = {
        "status": "SYNTHETIC_COUNTEREXAMPLES_ONLY_NO_MODEL_RESULTS",
        "case_groups": 5,
        "cases": {
            "nested_threshold_detection_F1_nonmonotonic": {"rows": threshold_rows,
                "assumptions": "two real targets; no duplicates; each true prediction matches a different target",
                "conclusion": "standard monotone-risk calibration does not automatically transfer to this F1 loss"},
            "frame_mean_vs_pooled_micro_F1": {"examples": aggregates,
                "conclusion": "a guarantee for expected per-frame loss is not automatically a guarantee for pooled micro-F1"},
            "partial_annotation_worlds": {"observed_annotation_count": 1, "observed_known_matches": 0,
                "same_observed_predictions_and_annotations": True, "compatible_worlds": partial_worlds,
                "conclusion": "unmatched prediction correctness is not identified without label-completeness assumptions"},
            "universal_unknown_action_collapse": {"approved_sets": [sorted(s) for s in sets],
                "constant_uncertain_losses": losses,
                "conclusion": "even proper subsets can supply zero supervision if all allow uncertain; report intersections/action coverage"},
            "randomized_exploration_propensity_floor": {"N": n, "uniform_mix_weight": alpha,
                "sampling_probabilities": mixture, "minimum_probability": min(mixture),
                "maximum_uniform_target_importance_weight": max_uniform_target_weight,
                "scope": "single-draw parent sampling distribution; not correction of missing labels or training trajectory"},
        },
        "actual_activity": {"model_forwards": 0, "optimizer_updates": 0, "annotation_changes": 0,
                            "actual_images_cropped": 0, "datasets_created": 0},
    }
    with (HERE/"root_counterexamples.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"case_groups": result["case_groups"], "status": result["status"]}))


if __name__ == "__main__":
    main()
