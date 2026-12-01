"""Read-only audit of frozen JSON predictions and coordinate conventions.

No model imports, model execution, GT matching, F1, TP/FP/FN or semantic labels.
Only new research files in this directory are created, without overwriting.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("D:/classification/MD知识单组B1200步实验_20261026")
CONFIG = Path("D:/classification/教师接口试测_20261023/assets/qwen3_vl_4b/config.json")
SOURCES = {}


def read(path):
    raw = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8-sig"))


def retain(path):
    raw = path.read_bytes()
    SOURCES[str(path)] = hashlib.sha256(raw).hexdigest()
    return raw.decode("utf-8-sig")


def write_new(name, value):
    with (HERE/name).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def valid_box(b):
    return (isinstance(b, list) and len(b) == 4
            and all(not isinstance(x, bool) and isinstance(x, (float, int)) and math.isfinite(x) for x in b)
            and 0 <= b[0] < b[2] <= 1000 and 0 <= b[1] < b[3] <= 1000)


def raw_value(raw):
    try:
        stripped = raw.lstrip()
        if not stripped.startswith(("[", "{")):
            return None
        return json.JSONDecoder().raw_decode(stripped)[0]
    except (TypeError, ValueError):
        return None


def decoded_nested(value, width, height):
    if not isinstance(value, list):
        return []
    return [[b[0]*width/1000, b[1]*height/1000, b[2]*width/1000, b[3]*height/1000]
            for b in value if valid_box(b)]


def same_boxes(left, right):
    return len(left) == len(right) and all(
        len(a) == len(b) == 4 and all(math.isclose(x,y,rel_tol=0,abs_tol=1e-9) for x,y in zip(a,b))
        for a,b in zip(left,right))


def summary(records):
    return {"images": len(records), "reference_boxes": sum(len(r["boxes"]) for r in records),
            "reference_count_histogram": dict(Counter(len(r["boxes"]) for r in records)),
            "declared_sizes": {str(k):v for k,v in Counter((r["width"], r["height"]) for r in records).items()}}


def main():
    facts_path = HERE.parents[1]/"verified_local_facts.json"
    facts = read(facts_path)
    train = read(ROOT/"data/train.json")["records"]
    dev = read(ROOT/"data/development_labels.json")["records"]
    tasks = read(ROOT/"data/tasks.json")["tasks"]
    protocol = read(ROOT/"protocol.json")
    prompts = read(ROOT/"data/prompts.json")
    config = read(CONFIG)
    formats_source = retain(ROOT/"code/formats.py")
    runtime_source = retain(ROOT/"code/runtime.py")
    run_source = retain(ROOT/"code/run.py")
    assert "b[0]*width/1000" in formats_source and "b[1]*height/1000" in formats_source
    assert "round(b[0]*1000/record['width'])" in run_source
    assert "grid==[[1,28,28]]" in runtime_source
    assert "Locate every auroral vortex" in prompts["prompts"]["B_knowledge"]
    assert "Return [] if none" in prompts["prompts"]["B_knowledge"]
    expected_sources = {str(Path(k)):v for k,v in facts["sources"].items()}
    compared = []
    for path, actual in SOURCES.items():
        if path in expected_sources:
            assert actual == expected_sources[path], path
            compared.append(path)

    by_id = {r["id"]:r for r in train}
    quantization_errors = []
    for task in tasks:
        record = by_id[task["image_id"]]
        original = sorted(record["boxes"], key=tuple)
        expected = [[round(b[0]*1000/record["width"]), round(b[1]*1000/record["height"]),
                     round(b[2]*1000/record["width"]), round(b[3]*1000/record["height"])] for b in original]
        target = json.loads(task["primary_target"])
        assert target == expected and all(valid_box(b) for b in target)
        back = decoded_nested(target, record["width"], record["height"])
        for b, old in zip(back,original):
            for axis,(x,y) in enumerate(zip(b,old)):
                error=abs(x-y)
                dimension=record["width"] if axis%2==0 else record["height"]
                assert error <= dimension/2000 + 1e-8
                quantization_errors.append(error)

    per_stage, detailed = {}, []
    for stage in [0,1200]:
        counts, shapes, gen_tokens, joints = Counter(), Counter(), [], Counter()
        caps = walls = decoding_equal = 0
        widths, heights, recoverable_flat = [], [], 0
        for record in dev:
            path = ROOT/f"results/predictions/step_{stage:04d}/B_knowledge/{record['id']}.json"
            pred = read(path)
            assert pred["id"] == record["id"] and pred["image_sha256"] == record["sha256"]
            value = raw_value(pred["raw_output"])
            decoded = decoded_nested(value,record["width"],record["height"])
            assert same_boxes(decoded,pred["parsed"]["boxes"]), path
            decoding_equal += 1
            if valid_box(value):
                shapes["flat_four_valid_numbers"] += 1
                recoverable_flat += 1
            elif isinstance(value,list) and not value:
                shapes["empty_list"] += 1
            elif isinstance(value,list) and all(valid_box(b) for b in value):
                shapes["nested_boxes"] += 1
            else:
                shapes["other"] += 1
            count=len(decoded)
            counts[count]+=1
            joints[(len(record["boxes"]),count)]+=1
            caps+=bool(pred.get("cap_hit"))
            walls+=bool(pred.get("wall_stop"))
            gen_tokens.append(pred["generated_tokens"])
            if isinstance(value,list):
                for b in value:
                    if valid_box(b):
                        widths.append(b[2]-b[0]); heights.append(b[3]-b[1])
            if stage == 1200:
                detailed.append({"id":record["id"], "filename":record["filename"],
                                 "reference_count":len(record["boxes"]), "prediction_count":count,
                                 "raw_output":pred["raw_output"],
                                 "semantic_correctness_assigned":False})
        per_stage[str(stage)]={
            "images":len(dev),"strict_parser_prediction_count_histogram":dict(counts),
            "raw_shapes":dict(shapes),"cap_hit":caps,"wall_stop":walls,
            "generated_tokens_min_median_max":[min(gen_tokens),statistics.median(gen_tokens),max(gen_tokens)],
            "original_coordinate_decode_agreement":decoding_equal,
            "flat4_candidates_excluded_by_frozen_schema":recoverable_flat,
            "reference_prediction_count_joint":[{"reference":a,"predicted":b,"images":v} for (a,b),v in sorted(joints.items())],
            "normalized_width_common_values":Counter(widths).most_common(6),
            "normalized_height_common_values":Counter(heights).most_common(6),
        }

    double_records=[r for r in detailed if r["reference_count"] == 2]
    two_ref_capacity=sum(min(2,r["prediction_count"]) for r in double_records)
    overall_capacity=sum(min(r["reference_count"],r["prediction_count"]) for r in detailed)
    patch = config["vision_config"]["patch_size"]
    merge = config["vision_config"]["spatial_merge_size"]
    expected_side = protocol["input"]["expected_size"][0]
    raw_grid = expected_side//patch
    merged_grid = raw_grid//merge
    assert expected_side == 448 and raw_grid == 28 and merged_grid == 14
    result={
        "scope":"frozen metadata and raw output counts only; no semantic matching or localization scores",
        "training":summary(train),"development":summary(dev),"stages":per_stage,
        "training_target_coordinate_checks":{
            "tasks":len(tasks),"all_targets_equal_sorted_normalized_reference":True,
            "max_roundtrip_coordinate_error_pixels":max(quantization_errors),
            "scope":"static signed JSON targets and decoder, not all possible future crop paths"},
        "visual_geometry":{
            "input_side":expected_side,"patch_size":patch,"merge_size":merge,
            "raw_grid_side":raw_grid,"merged_spatial_grid_side":merged_grid,
            "merged_spatial_tokens":merged_grid**2,
            "merged_cell_spacing_in_input_pixels":patch*merge,
            "merged_cell_spacing_in_440px_original":440/merged_grid,
            "grid_spacing_is_hard_coordinate_quantization_limit":False,
            "repeated_deepstack_streams_are_new_spatial_positions":False},
        "capacity_diagnostics_not_recall_or_F1":{
            "images_with_two_recorded_reference_boxes":len(double_records),
            "predicted_one_on_two_reference_images":sum(r["prediction_count"]==1 for r in double_records),
            "maximum_one_to_one_coverage_of_these_12_references_by_count_alone":two_ref_capacity,
            "maximum_recorded_reference_coverage_by_count_alone_all46":overall_capacity,
            "not_actual_matches_or_full_GT_recall":True,
            "empty_only_local_scan_trigger_would_activate_images":sum(r["prediction_count"]==0 for r in detailed)},
        "frozen_sources_matched_to_prior_SHA":len(compared),
        "new_model_forwards":0,"new_real_optimizer_updates":0,
        "actual_annotation_changes":0,"localization_F1_or_TP_FP_FN_computed":False,
        "old_outputs_or_parser_modified":False,
    }
    for name,previous in SOURCES.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == previous, name
    write_new("existing_output_audit.json",result)
    write_new("descriptive_per_image.json",{"scope":"counts and raw output only", "records":detailed})
    write_new("source_binding.json",{"files":SOURCES,"read_sources_unchanged_at_end":True,
                                     "all_source_access_read_only":True})
    print(json.dumps({"stage0":per_stage["0"],"stage1200":per_stage["1200"],
                      "coordinate":result["training_target_coordinate_checks"],
                      "visual":result["visual_geometry"],
                      "capacity":result["capacity_diagnostics_not_recall_or_F1"],
                      "read_only_sources":len(SOURCES)},ensure_ascii=False))


if __name__=="__main__":
    main()
