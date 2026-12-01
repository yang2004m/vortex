import pathlib,hashlib,json,shutil,ast
BASE=pathlib.Path('D:/classification/知识选择性利用可行性实验_20261025')
ROOT=BASE/'attempt1'
SRC=pathlib.Path(__file__).resolve().parent
if ROOT.exists():raise RuntimeError('Recovery root exists; inspect, do not duplicate')
oldexit=json.loads((BASE/'review/supervisor_exit.json').read_text(encoding='utf-8'))
assert oldexit['exit_code']==1
events=[json.loads(l) for l in (BASE/'results/events.jsonl').read_text(encoding='utf-8').splitlines()]
done=[e for e in events if e['kind']=='update_complete'];starts=[e for e in events if e['kind']=='update_start']
assert len(done)==64 and len(starts)==65
for name in ['code','data','review','results','logs']:(ROOT/name).mkdir(parents=True,exist_ok=True)
def dump(rel,d):(ROOT/rel).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
oldbinding=json.loads((BASE/'binding.json').read_text(encoding='utf-8'))
for x in oldbinding['files']:assert sha(pathlib.Path(x['path']))==x['sha256']
for p in SRC.glob('*.py'):
    ast.parse(p.read_text(encoding='utf-8'));shutil.copyfile(p,ROOT/'code'/p.name)
for p in (BASE/'data').glob('*.json'):shutil.copyfile(p,ROOT/'data'/p.name)
shutil.copyfile(BASE/'批准方案原文.md',ROOT/'批准方案原文.md')
proto=json.loads((BASE/'protocol.json').read_text(encoding='utf-8'))
proto['asset_root']=str(BASE/'assets');proto['artifact_root']=str(BASE)
proto['budget']['wall_anchor_unix']=json.loads((BASE/'review/run_start.json').read_text(encoding='utf-8'))['unix']
proto['budget']['historical_completed_updates']=64;proto['budget']['historical_amp_skipped_batches']=1
proto['budget']['new_amp_skip_attempts_max']=24;proto['budget']['actual_completed_update_limit_including_replay']=4432
proto['recovery']={'attempt':1,'failed_root':str(BASE),'reason':'Stop rule incorrectly treated ordinary dynamic AMP backoff as fatal at step65; prior complete model52 snapshot lacks optimizer so exact state continuation cannot be claimed','action':'Restart from same signed COCO initialization; first64 completed updates replayed and counted, no model/seed/prompt/LR/batch/augmentation change','source_change':'AMP retries same batch with saved RNG/augmentation; scheduler advances only on actual completion','bitwise_replay_claim':False,'no_original_sources_edited':True}
dump('protocol.json',proto)
history=dict(root=str(BASE),events_path=str(BASE/'results/events.jsonl'),events_sha256=sha(BASE/'results/events.jsonl'),old_binding_sha256=sha(BASE/'binding.json'),supervisor_exit=oldexit,started_batches=65,completed_optimizer_updates=64,skipped_amp_batches=1,old_checkpoint52_has_optimizer=False,checkpoint52_sha256=sha(BASE/'results/checkpoints/few_detector_epoch04.pt'),replay_count_must_be_reported=64)
dump('review/previous_attempt.json',history)
dump('review/milestones.json',dict(preflight_PASS=False,formal_started_notified=False,all_detector_complete_notified=False,new_results_notified=False,failure_notified=False,final_delivery_notified=False))
files=oldbinding['files'].copy()
for folder in ['code','data']:
    for p in sorted((ROOT/folder).glob('*')):
        if p.is_file():files.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
for p in [ROOT/'protocol.json',ROOT/'review/previous_attempt.json',ROOT/'批准方案原文.md',BASE/'results/events.jsonl',BASE/'review/supervisor_exit.json',BASE/'logs/worker_stderr.log',BASE/'results/checkpoints/few_detector_epoch04.pt']:
    files.append(dict(path=str(p),sha256=sha(p),bytes=p.stat().st_size))
dump('binding.json',dict(files=files,versions=oldbinding['versions'],kind='Attempt1 prelaunch frozen correction with all original source/failed attempt provenance retained'))
dump('review/prepared_receipt.json',dict(state='ATTEMPT1_FROZEN_FOR_ZERO_UPDATE_RECOVERY_FIXTURE',binding_sha256=sha(ROOT/'binding.json'),items=len(files),historical_actual_completed=64,historical_amp_skipped=1))
print(json.dumps(dict(root=str(ROOT),binding_sha256=sha(ROOT/'binding.json'),items=len(files)),ensure_ascii=True),flush=True)
