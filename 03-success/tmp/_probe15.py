import json
r=json.load(open(r"D:\success\predict_boxes_all_schemes\cache\v2_run_report.json"))
print("keys:", list(r.keys()))
o=r["oof"]
print(json.dumps({k:v for k,v in o.items() if k not in ("folds","per_fold")}, indent=2))
print(json.dumps({f:{"R@1":d["recall@1_iou0.3"],"R@5@0.3":d["recall@5_iou0.3"],"R@5@0.5":d["recall@5_iou0.5"],"mIoU":d["mean_best_iou@5"],"n":d["n_pos_images"]} for f,d in o["per_fold"].items()}, indent=1))
