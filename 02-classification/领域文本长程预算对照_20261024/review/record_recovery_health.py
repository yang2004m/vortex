from pathlib import Path
import json,sys
from datetime import datetime,timezone
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'review'))
from journal_view_server import status

def rd(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
s=status();launch=rd(R/'launch.json');failed=rd(R/'results/failure_7480.json');now=datetime.now(timezone.utc).isoformat();assert s['attempt']==1 and s['absolute_step_completed']>313
pause=launch['started_unix']-datetime.fromisoformat(failed['time']).timestamp()
put(R/'review/recovery_attempt_1/recovery_health.json',{'state':'PASS_TRAINING_RESUMED','time':now,'journal_status':s,'failure_to_resume_supervisor_start_seconds':pause,'recovery_delay_minutes':pause/60,'actual_browser_page_observed_step':370,'actual_browser_page_observed_completed_updates':263,'browser_URL':'http://127.0.0.1:7951/review/index.html','page_status_matches_append_only_journal_semantics':True,'new_F1_available':False,'no_final_visual_case_audit_claim':True})
print(json.dumps({'state':s['state'],'current_step':s['absolute_step_completed'],'actual_updates':s['new_optimizer_updates_completed'],'replayed_updates':s['known_replayed_updates_so_far'],'delay_minutes':pause/60}))
