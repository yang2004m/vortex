"""Synthetic candidate-support limit. No images, annotations or model imports."""
from __future__ import annotations
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def area(box):
    return max(0, box[2]-box[0])*max(0, box[3]-box[1])


def containment(box, crop):
    intersection = [max(box[0], crop[0]), max(box[1], crop[1]),
                    min(box[2], crop[2]), min(box[3], crop[3])]
    return area(intersection)/area(box)


def max_matching(edges, target_count):
    best = 0
    for assignment in itertools.product(range(-1, target_count), repeat=len(edges)):
        chosen = [j for j in assignment if j >= 0]
        if len(set(chosen)) != len(chosen):
            continue
        if all(j < 0 or j in edges[i] for i, j in enumerate(assignment)):
            best = max(best, len(chosen))
    return best


def main():
    targets = [[10, 10, 30, 30], [70, 70, 90, 90]]
    scopes = [[0, 0, 40, 40]]
    threshold = .5
    edges = [[j for j, box in enumerate(targets) if containment(box, crop) >= threshold]
             for crop in scopes]
    k = max_matching(edges, len(targets))
    assert k == 1
    tiles = [[0, 0, 55, 55], [45, 0, 100, 55],
             [0, 45, 55, 100], [45, 45, 100, 100]]
    large = [20, 20, 80, 80]
    tile_containment = [containment(large, tile) for tile in tiles]
    assert all(any(tile[0] <= x < tile[2] and tile[1] <= y < tile[3] for tile in tiles)
               for x in range(100) for y in range(100))
    assert math.isclose(max(tile_containment), 1225/3600)
    result = {
        "status": "SYNTHETIC_RESTRICTED_PATH_BOUND_ONLY",
        "case_groups": 1,
        "assumptions": ["one prediction at most per candidate", "prediction is inside candidate observation scope",
                        "one-to-one threshold matching", "no extra discovery or outside-scope extrapolation"],
        "targets": targets, "candidate_scopes": scopes, "threshold": threshold,
        "feasible_target_edges": edges, "maximum_distinct_targets_reachable": k,
        "target_count": len(targets), "recall_upper_bound": k/len(targets),
        "best_F1_upper_bound_with_perfect_precision": 2*k/(k+len(targets)),
        "bound_is_general_Qwen_limit": False,
        "tile_counterexample": {"tiles": tiles, "target": large,
                                "all_unit_pixel_cells_covered": True,
                                "individual_tile_containment": tile_containment,
                                "full_pixel_coverage_implies_full_instance_observation": False},
        "real_model_forwards": 0, "real_optimizer_updates": 0,
        "real_annotation_changes": 0, "actual_images_cropped": 0,
    }
    with (HERE/"candidate_discovery_check.json").open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
    print(json.dumps({"restricted_recall_upper_bound": result["recall_upper_bound"],
                      "maximum_tile_containment": max(tile_containment),
                      "actual_model_activity": 0}))


if __name__ == "__main__":
    main()
