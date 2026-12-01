from pathlib import Path
import json,hashlib,sys
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"review"))
from grouped_metrics import test
s=json.loads((ROOT/"results/pipeline_status.json").read_text(encoding="utf-8"))
definition={"requested_utc_recorded":datetime.now(timezone.utc).isoformat(),"generations_already_completed_at_recording":s["generations_completed"],"original_training_binding_unchanged":True,"group_by":"human GT count:0,1,>=2","iou_primary":0.5,"strict_greater_than":True,"multiple_any_hit":{"hit":{"TP":1,"FP":0,"FN":0,"ignore_extra_predictions":True},"no_hit_nonempty_prediction":{"TP":0,"FP":1,"FN":1},"no_hit_empty_prediction":{"TP":0,"FP":0,"FN":1}},"single":"ordinary pooled instance detection F1 over single-target images, additional unmatched boxes still FP","negative":"FP per image and valid-empty rate, F1 null","original_pooled_all_targets_retained":True,"no_new_training_or_generation":True}
(ROOT/"review/grouped_metric_definition.json").write_text(json.dumps(definition,ensure_ascii=False,indent=2),encoding="utf-8")
files=[ROOT/"review/grouped_metrics.py",ROOT/"review/grouped_metric_definition.json"]
(ROOT/"review/grouped_metric_source_binding.json").write_text(json.dumps({"files":[{"path":p.relative_to(ROOT).as_posix(),"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in files],"tests":test()},ensure_ascii=False,indent=2),encoding="utf-8")
print(json.dumps(test()))
