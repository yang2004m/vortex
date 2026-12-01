import json; s=json.load(open(r"D:\success\predict_boxes_all_schemes\reports\_sp_run.json")); [print(k, v) for k,v in s["checkpoints"].items()]
