"""Prepare the explicitly authorized fresh200 run; old experiment stays read-only."""
import ast,csv,hashlib,json,shutil
from pathlib import Path
from datetime import datetime,timezone,timedelta
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OLD=ROOT.parent/'PPCAM原方案复现_20261027';NEW=ROOT/'PPCAM200_20261028'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
assert not NEW.exists(),'never overwrite or duplicate a prepared run'
NEW.mkdir()
for d in ['code','data','source_snapshot/legacy_models','results','logs','review']: (NEW/d).mkdir(parents=True,exist_ok=True)
for name in ['common.py','model_adapter.py','status.py','supervise.py']:shutil.copyfile(OLD/'code'/name,NEW/'code'/name)
for p in (OLD/'source_snapshot/legacy_models').glob('*.py'):shutil.copyfile(p,NEW/'source_snapshot/legacy_models'/p.name)
for name in ['train_5475.csv','validation_edited603.csv','localization_inputs.csv','original_5475_manifest.csv']:shutil.copyfile(OLD/'data'/name,NEW/'data'/name)
shutil.copyfile(ROOT/'CAM/data/paired_batches.npy',NEW/'data/paired_batches_first100.npy')
plan=np.load(NEW/'data/paired_batches_first100.npy');print('BATCH_PLAN',plan.shape,str(plan.dtype),plan[0,0].tolist(),flush=True)
assert plan.shape==(100,684,8)
rows=list(csv.DictReader((NEW/'data/train_5475.csv').open(encoding='utf-8-sig')))
if np.issubdtype(plan.dtype,np.integer):
 assert plan.min()>=0 and plan.max()<5475
 indices=plan.astype(np.int64)
else:
 lookup={r['source_id']:i for i,r in enumerate(rows)}
 indices=np.array([lookup[str(x)] for x in plan.reshape(-1)],dtype=np.int64).reshape(plan.shape)
for epoch in indices:assert len(set(epoch.reshape(-1).tolist()))==5472
np.save(NEW/'data/paired_indices_first100.npy',indices)
source=(OLD/'code/train_ppcam.py').read_text(encoding='utf-8')
start=source.index('@torch.no_grad()\ndef export_maps(');end=source.index('\n\ndef main():',start)
source=source[:start]+'from readout_export import export_maps\n'+source[end:]
source=source.replace('T_max=100','T_max=config["epochs"]')
source=source.replace('range(1, 101)','range(1, config["epochs"] + 1)')
source=source.replace('epochs100','epochs200').replace('{epoch}/100','{epoch}/200')
source=source.replace('attempts == 68400','attempts == 136800')
source=source.replace('weights, 100, "training_unaugmented_final"','weights, 200, "training_unaugmented_final"')
source=source.replace('"epochs": 100, "attempts"','"epochs": 200, "attempts"')
oldloader='''    train_loader = torch.utils.data.DataLoader(ManifestDataset(train_rows, True), batch_size=8,
                                              shuffle=True, num_workers=0, pin_memory=False, drop_last=True)'''
newloader='''    paired_indices = np.load(ROOT / "data/paired_indices_first100.npy")
    class PairedEpochSampler:
        epoch_index = 0
        def __iter__(self):
            return iter(paired_indices[self.epoch_index % 100].tolist())
        def __len__(self):
            return 684
    epoch_sampler = PairedEpochSampler()
    train_loader = torch.utils.data.DataLoader(ManifestDataset(train_rows, True), batch_sampler=epoch_sampler,
                                              num_workers=0, pin_memory=False)'''
assert oldloader in source;source=source.replace(oldloader,newloader)
source=source.replace('        begin = time.monotonic()\n        model.train()','        begin = time.monotonic()\n        epoch_sampler.epoch_index = epoch - 1\n        model.train()')
anchor='    assert attempts == 136800 and updates + skips == attempts'
assert source.count(anchor)==1
milestone='''        if epoch == 100:
            milestone_file = checkpoints / "epoch100.pt"
            shutil.copyfile(checkpoints / "last.pt", milestone_file)
            milestone_sha = sha(milestone_file)
            write_json(ROOT / "review/epoch100_lock.json", {"epoch":100,"file":str(milestone_file.relative_to(ROOT)),"sha256":milestone_sha})
            export_maps(model, "epoch100", milestone_sha)
            event("epoch100_localization_export_complete", actual_optimizer_updates=updates)
'''
source=source.replace(anchor,milestone+anchor)
source=source.replace('    start = time.monotonic()','    start = time.monotonic()')
ast.parse(source);(NEW/'code/train_ppcam.py').write_text(source,encoding='utf-8')
protocol=json.loads((OLD/'protocol.json').read_text(encoding='utf-8'))
protocol.update({'version':2,'frozen_at':datetime.now(timezone(timedelta(hours=8))).isoformat(),'objective':'User explicitly chose independent fresh200-epoch PPCAM run with original/PSA/soft-coupling readouts','epochs':200,'maximum_training_batch_attempts':136800,'scheduler':'CosineAnnealingLR_Tmax200_eta_min0_step_after_validation','wall_hours':8,'new_results_budget_GiB':4,'maximum_AMP_skips':512,'preflight_accounting':{'pending':True},'initialization':'fresh seed26, no old trained weights, no ImageNet','paired_order':'epochs1-100 exact saved old68400 batch identities; epochs101-200 repeat that100-epoch identity cycle with continuing augmentation/RNG; this planned second cycle is not failure replay','epoch100_comparison':'new200-schedule intermediate milestone; differs from old100-run cosineTmax100, not a pure continuation or strict single-variable epochs effect','checkpoints':['initial','last_each_epoch','best_by_classification_accuracy','epoch100','final200'],'exports':['epoch100','final200','original_classification_accuracy_selected_best'],'soft_coupling':{'role':'inference readout only, not new training loss','alpha':.5,'temperature':1.,'D':'raw signed S1-S0','map':'PSA*(.5+.5*sigmoid(D))','no_localization_parameter_search':True},'annotation_policy':'existing39/45 known-incomplete for diagnosis; new manually selected annotations not yet fixed, no full-GT F1 claimed','previous_experiments':'all remain paused; this authorization only covers new200 run'})
protocol['eval']['PPCAM_soft']='PSA*(.5+.5*sigmoid(S1-S0)); fixed alpha.5,T1; same normalize/resize/threshold';protocol['eval']['historical_localization_exports']=3
protocol['eval']['automatic_localization_F1']=False
write(NEW/'protocol.json',protocol)
write(NEW/'review/authorization.json',{'user_choice':'从头训练，总计200轮（推荐；独立新实验）','scope':'fresh200 original PPCAM training; three localization readouts; no new aux loss','training_updates_before_start':0,'old_runs_read_only':True})
(NEW/'README.md').write_text('# PPCAM独立200轮实验\n\n用户明确选择从头200轮。fresh seed26、原5475训练/603同源编辑验证、batch8、AdamW1e-4、WD.05、cosineTmax200。原100轮批次身份表循环两次；增强随机状态持续，不是故障重放。\n\n保留epoch100/final200及按分类准确率选择best；原PPCAM、PSA和类别差分软耦合读出共用权重。软耦合未进入训练loss。8小时/4GiB/剩余20GiB门限，无自动恢复。旧实验及自动跟进保持暂停。\n\n新100轮中间点使用200轮余弦日程，不能宣称与旧Tmax100结果只差追加轮次。现有39图标注漏标，正式F1仍待标注完整确认。\n',encoding='utf-8')
write(NEW/'review/preparation_receipt.json',{'source_training_code':str(OLD/'code/train_ppcam.py'),'source_training_sha256':sha(OLD/'code/train_ppcam.py'),'source_model_adapter_sha256':sha(OLD/'code/model_adapter.py'),'model_adapter_exact_copy':sha(OLD/'code/model_adapter.py')==sha(NEW/'code/model_adapter.py'),'source_paired_identity_sha256':sha(ROOT/'CAM/data/paired_batches.npy'),'paired_shape':list(plan.shape),'source_preparer_sha256':sha(Path(__file__)),'new_GPU_forwards':0,'new_optimizer_updates':0})
print(str(NEW),flush=True)
