import json
j=json.load(open(r"D:\success\predict_boxes_all_schemes\reports\_ecpr_checks.json",encoding="utf-8"))
print("runtime_s", j["runtime_s"])
for r in j["checkpoints"]: print(r["fold"], r["sha256"], r["byte_identical"], r["best_epoch"], r["method"])
print(json.dumps(j["cdg_e3_strict"]["files"], indent=0))
print("top5_score_max_delta", j["cdg_e3_strict"]["top5_score_max_delta"])
print(json.dumps(j["vs_ecpr_reported"]["phase11_summary_D8"], ensure_ascii=False))
print(json.dumps(j["setB"]["windows_per_image"], ensure_ascii=False))
