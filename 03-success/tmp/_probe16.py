import json
r=json.load(open(r"D:\success\predict_boxes_all_schemes\cache\v2_run_report.json"))
print("keys:", list(r.keys()))
print("check:", json.dumps({k:{kk:vv for kk,vv in v.items() if kk in ("rows_mine","rows_ref","images","rank_alignment_ok","max_abs_box_diff","max_abs_score_diff","n_images_identical_to_shared_topk")} for k,v in r["check"].items() if isinstance(v,dict) and "rows_mine" in v}, indent=1))
print("oof:", json.dumps(r["oof"]["metrics_setA_oof"], indent=1))
print("setb:", r["setb"])
