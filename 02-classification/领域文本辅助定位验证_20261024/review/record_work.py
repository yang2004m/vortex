import json,sys
from pathlib import Path
r=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(r/"code"))
from common import dump,utc,sha
s=json.loads((r/"results/pipeline_status.json").read_text(encoding="utf-8"))
dump(r/"review/work_status.json",{"state":"formal_training","time":utc(),"root":str(r),"formal_session":29154,"audit_waiter_session":45157,"actual_worker_pid":s["pid"],"binding_sha256":sha(r/"binding.json"),"train_images":275,"evaluation_images":46,"actual_preflight_updates":3,"actual_preflight_synthetic_generations":1,"formal_updates_max":360,"formal_generations_max":138,"fixed_export":"20261024_182733_bca4052b","old_tasks_not_restarted":True,"automatic_additional_trial":False,"no_new_agents":True,"remaining":["finish all3 final120 and lock","all138 heldout generations","same-author numeric/file audit","4 preselected actual visual checks","concise results report and source CSV"]})
