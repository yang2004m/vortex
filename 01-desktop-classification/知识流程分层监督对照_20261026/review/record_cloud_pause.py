from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code'))
from shared import *
assert not (ROOT/'launch.json').exists()
assert read(ROOT/'review/preflight_wrapper_exit.json')['exit_code']==0
state=read(ROOT/'review/work_status.json');state.update(state='HUMAN_PAUSED_LOCAL_TRAINING_PREPARE_CLOUD_FILES',time=utc(),
    latest_user_request='那你先别进行实验了，你先告诉我准备好文件，我准备租一台云服务器跑',
    formal_training_started=False,real_successful_updates=0,real_generations=0,
    local_synthetic_updates_completed=3,local_synthetic_generation_calls=1,
    automatic_resume=False,cloud_start_requires_further_human_instruction=True)
dump(ROOT/'review/work_status.json',state)
event('已暂停本机训练，正在准备云端移植文件',real_updates=0,cloud_GPU_started=False)
dump(ROOT/'review/human_cloud_pause.json',state,new=True)
print(json.dumps({'state':state['state'],'real_updates':0,'new_model_calls':0}))
