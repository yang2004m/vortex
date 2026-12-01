"""Analytic localization mechanisms, synthetic rectangles only, no model calls."""
from __future__ import annotations
import itertools
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def intersection(a,b):
    return [max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]


def iou(a,b):
    inter=area(intersection(a,b))
    union=area(a)+area(b)-inter
    return inter/union if union else 0


def main():
    cases={}
    target=[100,100,200,200]
    crop=[160,100,260,200]
    visible_box_fraction=area(intersection(target,crop))/area(target)
    best=-1
    enumerated=0
    for x1,x2 in itertools.combinations(range(160,261,10),2):
        for y1,y2 in itertools.combinations(range(100,201,10),2):
            score=iou([x1,y1,x2,y2],target)
            assert score<=visible_box_fraction+1e-12
            best=max(best,score);enumerated+=1
    assert math.isclose(best,.4) and math.isclose(best,visible_box_fraction)
    cases["crop_repairability_upper_bound"]={
        "target":target,"crop":crop,"box_area_containment_fraction":visible_box_fraction,
        "max_possible_IoU_for_any_output_box_inside_crop":visible_box_fraction,
        "attaining_box":intersection(target,crop),"synthetic_boxes_enumerated":enumerated,
        "bound":"IoU(Bhat,B)<=area(B intersect C)/area(B) for Bhat subset C",
        "proof":"intersection area <= area(B intersect C); union area >= area(B); equality at Bhat=B intersect C when nonempty",
        "box_area_containment_is_photometric_visibility":False,
        "applies_to_unconstrained_full_image_coordinate_extrapolation":False,
    }

    width,crop_width,normalized_error=440,160,.01
    cases["local_coordinates_and_scale"]={
        "global_width":width,"crop_width":crop_width,
        "same_normalized_model_error_assumption":normalized_error,
        "global_pixel_error":width*normalized_error,
        "local_reprojected_pixel_error":crop_width*normalized_error,
        "geometric_scale_factor":width/crop_width,
        "actual_model_normalized_error_is_equal_claim":False,
        "50px_object_at448_global":50*448/440,
        "50px_object_at448_crop160":50*448/160,
        "local_transform":"x=x0+crop_width*u/1000; y=y0+crop_height*v/1000",
    }
    # Round-trip tests with non-square crops and fractional coordinates.
    roundtrip_max=0
    for x0,y0,cw,ch in [(0,0,160,120),(7,13,91,57),(101,99,233,301)]:
        for u,v in [(0,0),(123.4,987.6),(500,500),(1000,1000)]:
            x,y=x0+cw*u/1000,y0+ch*v/1000
            u_back,v_back=(x-x0)*1000/cw,(y-y0)*1000/ch
            roundtrip_max=max(roundtrip_max,abs(u-u_back),abs(v-v_back))
    assert roundtrip_max<1e-9
    cases["crop_coordinate_roundtrip"]={"synthetic_points":12,"max_error":roundtrip_max,
                                        "new_crop_image_or_model_inputs_created":0}

    search,observable,repair=.8,.9,.85
    cases["single_path_success_decomposition"]={
        "P_search_covers_target":search,"P_sufficient_view_given_search":observable,
        "P_IoU_success_given_both":repair,"path_success":search*observable*repair,
        "independence_assumption":False,
        "is_F1_formula_or_measured_pipeline_result":False,
        "scope":"one stipulated sequential path, not a sum of bypass/fallback paths"}

    t,p,g,k=20,40,40,20
    before=2*t/(p+g)
    rows=[]
    for gained in [4,8]:
        after=2*(t+gained)/(p+k+g)
        assert (after>before)==(gained/k>t/(p+g))
        rows.append({"new_matches_after_rematching":gained,"after_F1":after})
    cases["adding_candidates_can_hurt_F1"]={
        "synthetic_T":t,"synthetic_P":p,"synthetic_G":g,"added_predictions":k,
        "before_F1":before,"rows":rows,
        "improvement_iff":"actual maximum matching gain / added predictions > T/(P+G)",
        "not_metrics_on_real_incomplete_annotations":True}

    a,b=[0,0,60,60],[10,0,70,60]
    cases["NMS_can_remove_two_distinct_overlapping_instances"]={
        "synthetic_boxes":[a,b],"IoU":iou(a,b),"example_NMS_threshold":.5,
        "distinct_instance_identity_is_external_assumption":True,
        "example_proves_actual_aurora_NMS_failure":False}

    aa,bb=[0,0,10,10],[20,0,30,10]
    l1=lambda x,y:sum(abs(a-b) for a,b in zip(x,y))
    ordered=l1(aa,bb)+l1(bb,aa)
    set_loss=min(ordered,l1(aa,aa)+l1(bb,bb))
    assert ordered==80 and set_loss==0
    cases["set_identity_and_sequence_order"]={
        "same_two_boxes_in_reverse_order":True,"ordered_coordinate_L1":ordered,
        "minimum_bipartite_coordinate_L1":set_loss,
        "this_is_not_actual_Qwen_token_CE":True,
        "sequence_SFT_inherently_unable_to_detect_multiple_objects_claim":False}

    cases["lost_information_cannot_be_recovered_by_repetition"]={
        "assumptions":"two equally likely targets have identical frozen representation but opposite binary labels",
        "best_binary_probability":.5,"minimum_expected_BCE":math.log(2),
        "minimum_classification_error":.5,
        "actual_Qwen_features_proven_identical":False,
        "crop_or_adaptation_may_change_representation":True}

    cases["learned_self_mask_can_reject_everything"]={
        "toy_loss":"q*L with L=1 and q in [0,1], no action supervision",
        "minimizing_q":0,"minimum_loss":0,
        "repair":"training eligibility masks from approved records; action labels separately supervised, evaluate per action",
        "all_router_errors_solved_by_adding_CE_claim":False}

    constant_box,gt=[80,80,100,100],[140,140,160,160]
    cases["cross_view_consistency_needs_anchor"]={
        "two_views_both_contain_constant_prediction_and_target":True,
        "reprojected_prediction_both_views":constant_box,
        "cross_view_L1":0,"per_view_L1_to_target":l1(constant_box,gt),
        "target":gt,"consistency_alone_certifies_correctness":False}

    tokens0,tokens1=(448//32)**2,(672//32)**2
    one_stream=tokens0*2560*2*275
    cases["resource_geometry_only"]={
        "merged_tokens_at448":tokens0,"merged_tokens_at672":tokens1,
        "token_ratio":tokens1/tokens0,
        "dense_attention_matrix_element_ratio_if_other_conditions_equal":(tokens1/tokens0)**2,
        "actual_peak_memory_or_wall_time_ratio_measured":False,
        "one_FP16_196_by2560_stream_for275_raw_bytes":one_stream,
        "one_stream_MiB":one_stream/(1024**2),
        "feature_cache_actually_generated":False,
        "extra_views_inference_cost_is_free":False}

    result={"status":"SYNTHETIC_GEOMETRY_AND_COUNTEREXAMPLES_ONLY",
            "client_date":"2026-11-01","case_groups":len(cases),"cases":cases,
            "real_model_forwards":0,"real_optimizer_updates":0,
            "real_annotation_changes":0,"actual_images_cropped":0}
    with (HERE/"mechanism_checks.json").open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({"groups":len(cases),"crop_upper_bound":visible_box_fraction,
                      "max_enumerated_IoU":best,"enumerated":enumerated,
                      "roundtrip_error":roundtrip_max,"resource":cases["resource_geometry_only"]},ensure_ascii=False))


if __name__=="__main__":
    main()
