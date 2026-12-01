import json
W=r"D:\success\predict_boxes_all_schemes"
r=json.load(open(W+r"\cache\v1_run_report.json"))
print("keys:", list(r.keys()))
o=r["oof"]
print(json.dumps({k:v for k,v in o.items() if k!="per_fold"}, indent=2))
print("per_fold:", json.dumps({f:{"R@5@0.3":d["recall@5_iou0.3"],"mIoU":d["mean_best_iou@5"],"n":d["n_pos_images"]} for f,d in o["per_fold"].items()}, indent=1))
c=r["check_fusion"]
print("score diffs:", json.dumps({k:{"max":v["max_abs"]} for k,v in c["score_diffs"].items()}, indent=1))
