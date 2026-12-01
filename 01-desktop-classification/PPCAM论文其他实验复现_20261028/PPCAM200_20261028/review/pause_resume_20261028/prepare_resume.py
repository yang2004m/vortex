"""CPU-only prepare an isolated continuation; never launches or updates weights."""
import ast,csv,hashlib,json,random,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
import torch
BASE=Path(__file__).resolve().parent;ORIGINAL=BASE.parents[1];NEW=ORIGINAL/'resume_01'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,v):
 with p.open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2)
receipt=read(BASE/'pause_receipt.json');assert receipt['status']=='USER_PAUSED_DURABLE_CHECKPOINT_READY' and not receipt['tail_after_checkpoint']
assert receipt['epoch_completed']==39 and receipt['checkpoint_attempts']==26676
for name in ['worker_process_exit','supervisor_exit','train_wrapper_exit']:assert read(ORIGINAL/'review'/f'{name}.json')['exit_code']==99
for r in read(ORIGINAL/'review/freeze.json')['files']:assert sha(ORIGINAL/r['path'])==r['sha256']
checkpoint=Path(receipt['checkpoint']);assert sha(checkpoint)==receipt['checkpoint_sha256']
assert not NEW.exists(),'do not overwrite prepared continuation'
NEW.mkdir();shutil.copytree(ORIGINAL/'code',NEW/'code');shutil.copytree(ORIGINAL/'data',NEW/'data');shutil.copytree(ORIGINAL/'source_snapshot',NEW/'source_snapshot')
for d in ['review','logs','results/checkpoints']: (NEW/d).mkdir(parents=True,exist_ok=True)
for name in ['protocol.json','README.md']:shutil.copyfile(ORIGINAL/name,NEW/name)
for name in ['events.jsonl','learning_curve.csv','validation_predictions.jsonl']:shutil.copyfile(ORIGINAL/'results'/name,NEW/'results'/name)
shutil.copyfile(ORIGINAL/'results/checkpoints/best.pt',NEW/'results/checkpoints/best.pt')
for name in ['gpu_preflight.json','cpu_check.json','gpu_preflight_start.json']:shutil.copyfile(ORIGINAL/'review'/name,NEW/'review'/name)
source=(ORIGINAL/'code/train_ppcam.py').read_text(encoding='utf-8')
def replace(old,new):
 global source
 assert source.count(old)==1,old[:100];source=source.replace(old,new)
replace('    config = read_json(ROOT / "protocol.json")','''    resume_begin = time.monotonic()
    if os.environ.get("PPCAM_EXPLICIT_USER_RESUME") != "1":
        raise RuntimeError("Paused: explicit user-requested resume launcher is required")
    config = read_json(ROOT / "protocol.json")
    resume_plan = read_json(ROOT / "resume_plan.json")
    assert sha(Path(resume_plan["checkpoint"])) == resume_plan["checkpoint_sha256"]
    assert sha(ROOT / "protocol.json") == resume_plan["original_protocol_sha256"]''')
replace('    start = read_json(ROOT / "review/gpu_preflight_start.json")["monotonic"]','    start = resume_begin - resume_plan["active_elapsed_seconds_used_before_pause"]')
replace('''    new_bytes = sum(p.stat().st_size for folder in (ROOT / "results", ROOT / "logs")
                    for p in folder.rglob("*") if p.is_file())''','''    new_bytes = sum(p.stat().st_size for p in ROOT.parent.rglob("*") if p.is_file())''')
replace('    checkpoints.mkdir(exist_ok=False)','    checkpoints.mkdir(exist_ok=True)')
start=source.index('    atomic_checkpoint(checkpoints / "initial.pt"');end=source.index('    protocol_sha =',start)
source=source[:start]+'''    resume_state = torch.load(Path(resume_plan["checkpoint"]), map_location="cpu", weights_only=False)
    assert resume_state["epoch_completed"] == 39 and resume_state["attempts"] == 26676
    model.load_state_dict(resume_state["model"], strict=True)
    optimizer.load_state_dict(resume_state["optimizer"])
    scheduler.load_state_dict(resume_state["scheduler"])
    scaler.load_state_dict(resume_state["scaler"])
    assert scheduler.state_dict()["T_max"] == 200
'''+source[end:]
replace('"initial_sha256": sha(checkpoints / "initial.pt"), "fresh_initialization": True,','"initial_sha256": resume_plan["logical_run_initial_sha256"], "fresh_initialization": False, "resumed_from_epoch":39, "resume_checkpoint_sha256":resume_plan["checkpoint_sha256"],')
replace('event("run_start", pid=os.getpid(), training_images=5475, validation_images=603)','event("resume_start", pid=os.getpid(), training_images=5475, validation_images=603, resumed_epoch=39, actual_optimizer_updates=resume_state["actual_optimizer_updates"])')
replace('FORMAL_TRAINING_STARTED fresh_seed26 epochs200 batch8','FORMAL_TRAINING_RESUMED from_epoch39 target200 batch8')
start=source.index('    best_acc, best_epoch, updates, attempts, skips =');end=source.index('    for epoch in range(',start)
source=source[:start]+'''    best_acc = resume_state["best_validation_accuracy"]
    best_epoch = resume_state["best_epoch"]
    updates = resume_state["actual_optimizer_updates"]
    attempts = resume_state["attempts"]
    skips = resume_state["AMP_skips"]
    curve_file = ROOT / "results/learning_curve.csv"
    assert len(read_csv(curve_file)) == resume_state["epoch_completed"]
    random.setstate(resume_state["rng_python"])
    np.random.set_state(resume_state["rng_numpy"])
    torch.set_rng_state(resume_state["rng_torch"])
    torch.cuda.set_rng_state_all(resume_state["rng_cuda"])
'''+source[end:]
replace('for epoch in range(1, config["epochs"] + 1):','for epoch in range(resume_state["epoch_completed"] + 1, config["epochs"] + 1):')
ast.parse(source);(NEW/'code/train_ppcam.py').write_text(source,encoding='utf-8')
status=(NEW/'code/status.py').read_text(encoding='utf-8').replace('if kind == "run_start":','if kind in ("run_start", "resume_start"):');(NEW/'code/status.py').write_text(status,encoding='utf-8')
launch=(NEW/'code/launch.ps1').read_text(encoding='utf-8');launch='''param([switch]$UserRequestedResume)
if (-not $UserRequestedResume) { throw 'User paused this task. Resume requires a new explicit user request.' }
$env:PPCAM_EXPLICIT_USER_RESUME='1'
'''+launch;(NEW/'code/launch.ps1').write_text(launch,encoding='utf-8')
plan={'state':'PREPARED_ONLY_NOT_LAUNCHED','original_run':str(ORIGINAL),'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),'original_protocol_sha256':sha(ORIGINAL/'protocol.json'),'original_freeze_sha256':sha(ORIGINAL/'review/freeze.json'),'start_epoch':40,'completed_epochs':39,'target_epochs':200,'checkpoint_updates':26663,'checkpoint_AMP_skips':13,'checkpoint_attempts':26676,'logical_run_initial_sha256':sha(ORIGINAL/'results/checkpoints/initial.pt'),'active_elapsed_seconds_used_before_pause':receipt['active_elapsed_seconds_used'],'remaining_active_budget_seconds':receipt['remaining_active_budget_seconds'],'paused_time_excluded':True,'maximum_cumulative_run_output_GiB':4,'optimizer_scheduler_scaler_all_RNG_restored':True,'new_GPU_preflight_not_repeated':True,'no_automatic_recovery_or_launch':True,'old_partial_attempts_replayed':0,'prefix_files':{name:sha(ORIGINAL/'results'/name) for name in ['events.jsonl','learning_curve.csv','validation_predictions.jsonl']}}
write(NEW/'resume_plan.json',plan)
state=torch.load(checkpoint,map_location='cpu',weights_only=False)
import sys
sys.path.insert(0,str(NEW/'code'))
from model_adapter import build_model
torch.set_num_threads(4);model=build_model();model.load_state_dict(state['model'],strict=True)
opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.05);opt.load_state_dict(state['optimizer'])
sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=200);sched.load_state_dict(state['scheduler'])
assert sched.state_dict()==state['scheduler']
assert len(opt.state)==152 and {int(s['step'].item()) for s in opt.state.values()}=={26663}
for k,v in model.state_dict().items():assert torch.equal(v,state['model'][k])
restored=opt.state_dict()
assert restored['param_groups']==state['optimizer']['param_groups']
for pid,values in state['optimizer']['state'].items():
 for k,v in values.items():assert torch.equal(restored['state'][pid][k],v) if torch.is_tensor(v) else restored['state'][pid][k]==v
random.setstate(state['rng_python']);a=random.random();random.setstate(state['rng_python']);assert a==random.random()
np.random.set_state(state['rng_numpy']);a=np.random.rand();np.random.set_state(state['rng_numpy']);assert a==np.random.rand()
torch.set_rng_state(state['rng_torch']);a=torch.rand(8);torch.set_rng_state(state['rng_torch']);assert torch.equal(a,torch.rand(8))
assert len(state['rng_cuda'])==1 and state['rng_cuda'][0].dtype==torch.uint8
assert set(['scale','growth_factor','backoff_factor','growth_interval','_growth_tracker'])<=set(state['scaler'])
for file in (NEW/'code').glob('*.py'):ast.parse(file.read_text(encoding='utf-8'))
write(NEW/'review/resume_CPU_check.json',{'status':'PASS','model_tensors_exact':152,'optimizer_parameters_exact':152,'optimizer_steps':26663,'scheduler_exact':True,'scaler_state_preserved':True,'Python_NumPy_Torch_CPU_RNG_roundtrip':True,'CUDA_RNG_preserved_CPU_tensor_only':True,'GPU_execution_validation':'not run while user pause is active; restore at explicit resume before next batch','next_training_batch':'epoch40,batch1,attempt26677','new_model_forwards':0,'new_optimizer_updates':0,'new_GPU_initialization':False})
text='''# 已暂停：第39轮结束，可从第40轮继续

原训练进程已按用户请求退出，完整检查点保留模型、AdamW、200轮余弦调度器、AMP及Python/NumPy/Torch/CUDA随机状态。日志与检查点一致：26676批次尝试，26663有效更新，13跳步，没有尾部批次需要重放。

本目录是单独准备的续训工作区，尚未启动。保留原39轮日志、曲线、预测和原best；原目录、源代码与检查点只读。续训加载完整状态，不重新初始化权重，也不重复已经完成的批次。CPU已逐张量验证模型及优化器恢复一致；GPU随机状态将在用户明确继续后、第一批训练前恢复。

用户明确说继续后，执行 `code/launch.ps1 -UserRequestedResume`。入口有一次启动门禁；暂停期间禁止执行该命令或恢复任何旧automation。

8小时预算保留已消耗8062.25秒，剩余20737.75秒，暂停时间不消耗训练预算；整个原运行及续训目录合计4GiB、剩余磁盘20GiB门限不变。按暂停前速度，剩余预算未必足够完成200轮；不自动加预算或恢复失败。
'''
(NEW/'README.md').write_text(text,encoding='utf-8')
files=[]
for folder in ['code','data','source_snapshot']:
 for p in sorted((NEW/folder).rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts:files.append({'path':str(p.relative_to(NEW)),'sha256':sha(p),'bytes':p.stat().st_size})
for p in [NEW/'protocol.json',NEW/'README.md',NEW/'resume_plan.json',NEW/'review/resume_CPU_check.json',checkpoint,ORIGINAL/'review/freeze.json',ORIGINAL/'protocol.json',ORIGINAL/'results/events.jsonl',ORIGINAL/'results/learning_curve.csv',ORIGINAL/'results/validation_predictions.jsonl',ORIGINAL/'results/checkpoints/best.pt']:
 import os
 files.append({'path':os.path.relpath(p,NEW),'sha256':sha(p),'bytes':p.stat().st_size})
write(NEW/'review/freeze.json',{'files':files,'scope':'separately signed continuation source overlay; old25-item binding preserved','original_binding_sha256':sha(ORIGINAL/'review/freeze.json'),'pause_checkpoint_sha256':sha(checkpoint),'no_new_training_authorization':True})
write(NEW/'review/freeze_receipt.json',{'time':datetime.now(timezone(timedelta(hours=8))).isoformat(),'binding_sha256':sha(NEW/'review/freeze.json'),'protocol_sha256':sha(NEW/'protocol.json'),'files':len(files),'status':'RESUME_PREPARED_NOT_LAUNCHED'})
write(BASE/'resume_ready_receipt.json',{'time':datetime.now(timezone(timedelta(hours=8))).isoformat(),'status':'PAUSED_AND_RESUME_PREPARED','resume_workspace':str(NEW),'resume_plan_sha256':sha(NEW/'resume_plan.json'),'binding_sha256':sha(NEW/'review/freeze.json'),'checkpoint_sha256':sha(checkpoint),'CPU_check_sha256':sha(NEW/'review/resume_CPU_check.json'),'start_epoch':40,'new_model_forwards':0,'new_optimizer_updates':0,'resume_launched':False})
print(json.dumps(read(BASE/'resume_ready_receipt.json'),ensure_ascii=True))
