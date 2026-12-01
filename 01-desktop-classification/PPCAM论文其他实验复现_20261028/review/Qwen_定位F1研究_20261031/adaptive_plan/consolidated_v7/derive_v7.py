"""Counterexamples to v6 assumptions. Synthetic math only; no ML dependencies."""
from __future__ import annotations
import itertools
import json
import math
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent


def area(b):
    return max(0,b[2]-b[0])*max(0,b[3]-b[1])


def intersect(a,b):
    return [max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3])]


def iou(a,b):
    intersection=area(intersect(a,b))
    return intersection/(area(a)+area(b)-intersection)


def mutual_information(rows):
    joint=Counter(rows);nx=Counter(x for x,y in rows);ny=Counter(y for x,y in rows);n=len(rows)
    return sum((c/n)*math.log2((c/n)/((nx[x]/n)*(ny[y]/n))) for (x,y),c in joint.items())


def best_accuracy(rows):
    joint=Counter(rows);states={x for x,y in rows}
    return sum(max(c for (x,y),c in joint.items() if x==state) for state in states)/len(rows)


def main():
    cases={}
    cases["action_label_aliasing"]={
        "assumptions":"two full images share identical crop and candidate input but hidden continuation outside crop requires different actions",
        "label_probabilities":[.5,.5],"irreducible_action_error":.5,
        "minimum_expected_binary_CE":math.log(2),
        "true_crop_containment_can_be_reconstructed_from_crop_alone_claim":False,
        "repair":"geometry determines training eligibility; provide relevant context and use admissible action sets when ambiguity remains",
        "actual_aurora_identical_inputs_found":False}

    transformed=[]
    for box in [[80,90,120,110],[170,160,230,240],[250,270,270,290]]:
        cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
        width,height=box[2]-box[0],box[3]-box[1]
        crop=[cx-width,cy-height,cx+width,cy+height]
        local=[(box[0]-crop[0])/(crop[2]-crop[0]),(box[1]-crop[1])/(crop[3]-crop[1]),
               (box[2]-crop[0])/(crop[2]-crop[0]),(box[3]-crop[1])/(crop[3]-crop[1])]
        assert all(math.isclose(x,y) for x,y in zip(local,[.25,.25,.75,.75]))
        transformed.append({"box":box,"crop":crop,"local_box":local,"constant_box_IoU":iou(local,[.25,.25,.75,.75])})
    cases["GT_centered_crop_shortcut"]={
        "examples":transformed,"all_constant_geometry_predictions_perfect":True,
        "visual_information_used":False,"is_real_model_evaluation":False,
        "repair":"crop based on noisy image-generated-like candidate; test copy-candidate, constant-local-box and no-image baselines"}

    inner,outer,middle=[30,30,50,50],[0,0,80,80],[20,20,60,60]
    upper=math.sqrt(area(inner)/area(outer))
    best=0
    for x1,x2 in itertools.combinations(range(0,81,5),2):
        for y1,y2 in itertools.combinations(range(0,81,5),2):
            predicted=[x1,y1,x2,y2]
            a,b=iou(predicted,inner),iou(predicted,outer)
            assert a*b<=area(inner)/area(outer)+1e-12
            best=max(best,min(a,b))
    assert math.isclose(best,upper) and math.isclose(best,.25)
    cases["inconsistent_nested_target_units"]={
        "inner":inner,"outer":outer,"compromise":middle,
        "area_ratio":area(inner)/area(outer),"best_possible_minimum_IoU":upper,
        "compromise_IoU_to_inner":iou(middle,inner),"compromise_IoU_to_outer":iou(middle,outer),
        "boxes_enumerated":18496,
        "proof_scope":"nested rectangles; removing prediction outside outer improves both; with prediction inside outer, IoU(inner,H)<=area(inner)/area(H), IoU(outer,H)=area(H)/area(outer)",
        "is_local_annotation_disagreement_measurement":False}

    raw=[(a,b) for a in [0,1] for b in [0,1]]
    global_rows=[((a+b)/2,a) for a,b in raw]
    crop_rows=[(a,a) for a,b in raw]
    raw_rows=[((a,b),a) for a,b in raw]
    cases["reallocate_encoder_information_not_create_pixels"]={
        "assumptions":"independent two-bit raw input; target first bit; limited full encoder averages bits, crop encoder retains first bit",
        "I_Y_raw_bits":mutual_information(raw_rows),
        "I_Y_global_encoding_bits":mutual_information(global_rows),
        "I_Y_crop_encoding_bits":mutual_information(crop_rows),
        "global_best_accuracy":best_accuracy(global_rows),"crop_best_accuracy":best_accuracy(crop_rows),
        "crop_creates_new_raw_scene_information":False,
        "actual_Qwen_feature_information_measured":False}
    assert math.isclose(mutual_information(global_rows),.5)
    assert math.isclose(mutual_information(crop_rows),1)

    global448,context224,local448,global672=196,49,196,441
    cases["dual_view_token_accounting"]={
        "global448_then_context224_plus_local448_for_one_candidate":global448+context224+local448,
        "single_global672_spatial_tokens":global672,
        "same_spatial_tokens_implies_same_wall_time_or_memory":False,
        "two_call_rough_text_plus_visual_if748_text_tokens_each":2*748+441,
        "single_call_rough_text_plus_visual_if748_text_tokens":748+441,
        "special_tokens_candidate_metadata_and_generation_omitted":True,
        "visual_tokens_by_refined_candidate_count":{str(k):196+k*(49+196) for k in [1,2,3]},
        "new_runtime_support_verified":False}

    cases["geometric_necessity_not_observation_value"]={
        "toy_expected_loss_before":1,
        "extra_observation_cost":.2,
        "after_loss_no_new_usable_information":1,
        "net_gain_in_no_information_case":1-1-.2,
        "after_loss_informative_case":.3,
        "net_gain_in_informative_case":1-.3-.2,
        "low_containment_guarantees_expansion_improves_final_metric":False}

    old,new=[10,10,30,30],[12,10,32,30]
    cases["geometry_guard_no_universal_improvement"]={
        "old_box":old,"new_box":new,
        "if_GT_is_old_old_IoU":1,"if_GT_is_old_new_IoU":iou(new,old),
        "if_GT_is_new_old_IoU":iou(old,new),"if_GT_is_new_new_IoU":1,
        "geometry_only_guards_guarantee_non_degradation_for_unknown_GT":False,
        "scope":"any nonidentical boxes can serve as alternate possible truths; population performance requires data"}

    probabilities={"refine":.45,"expand":.45,"unsupported":.05,"uncertain":.05}
    allowed=["refine","expand"]
    event_loss=-math.log(sum(probabilities[a] for a in allowed))
    cases["admissible_action_event_loss"]={
        "predicted_probabilities":probabilities,"admissible_actions":allowed,
        "negative_log_allowed_probability":event_loss,
        "arbitrary_single_expand_label_loss":-math.log(probabilities["expand"]),
        "all_actions_admissible_loss":-math.log(sum(probabilities.values())),
        "generic_partial_label_objective_is_novel_claim":False,
        "broad_allowed_sets_supply_strong_information":False,
        "action_set_from_approved_scope_not_model_self_certification":True}
    assert event_loss < -math.log(probabilities["expand"])
    result={"status":"SYNTHETIC_COUNTEREXAMPLES_AND_IDENTITIES_ONLY","client_date":"2026-11-01",
            "case_groups":len(cases),"cases":cases,"real_model_forwards":0,"real_optimizer_updates":0,
            "real_annotation_changes":0,"actual_images_cropped":0}
    with (HERE/"principle_checks.json").open("x",encoding="utf-8",newline="\n") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2,allow_nan=False);stream.write("\n")
    print(json.dumps({"groups":len(cases),"ambiguous_nested_boxes_max_min_IoU":upper,
                      "constant_crop_shortcut":True,"global_encoder_information_bits":mutual_information(global_rows),
                      "crop_encoder_information_bits":mutual_information(crop_rows),
                      "action_event_loss":event_loss},ensure_ascii=False))


if __name__=="__main__":
    main()
