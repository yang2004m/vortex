from pathlib import Path
import json,hashlib,tarfile
ROOT=Path(__file__).resolve().parent.parent
folder=ROOT/'deployment/remote_evidence';archive=folder/'deployment_evidence_20261105_121150.tar.gz'
expected='87137e99cc4acee5d5ddddef77cb27a787320448b9f086ae1076f5d1d74ecfd6'
assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
out=folder/'verified_20261105_121150';out.mkdir(exist_ok=False)
with tarfile.open(archive,'r:gz') as t:
    members=t.getmembers();assert all(not Path(m.name).is_absolute() and '..' not in Path(m.name).parts and (m.isfile() or m.isdir()) for m in members)
    t.extractall(out)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
snap=read(out/'deployment_snapshot_20261105_121150.json');gpu=read(out/'run/gpu_check/receipt.json')
assert gpu['status']=='PASS' and len(gpu['cases'])==11 and gpu['counts']['discarded_optimizer_updates']==22
assert read(out/'run/cpu_check_exit.json')['exit_code']==read(out/'run/gpu_check_exit.json')['exit_code']==0
assert snap['coordinator_exists'] and snap['worker_exists'] and snap['last_durable_update']['counts']['optimizer_updates']>=345
seal=read(ROOT/'code_manifest.json');assert all(hashlib.sha256((ROOT/n).read_bytes()).hexdigest()==v for n,v in seal.items())
receipt=dict(status='FORMAL_TRAINING_STARTED',server='root@connect.westc.seetacloud.com:38685',remote_root='/root/autodl-tmp/qwen_unfreeze_20261105',
    jobs=27,expected_formal_optimizer_updates=189540,new_queue_submitted_once=True,coordinator_pid=snap['coordinator_pid'],
    current_job=snap['active_submission']['job'],worker_pid=snap['active_submission']['pid'],snapshot_utc=snap['checked_utc'],
    last_verified_formal_updates=snap['last_durable_update']['counts']['optimizer_updates'],cpu_tests=3,gpu_cases=11,
    gpu_discarded_optimizer_updates=22,gpu_encoder_images=56,gpu_head_images=52,full_vision_check_peak_gib=snap['full_visual_peak_bytes']/1024**3,
    evidence_archive_sha256=expected,archive_sha256=read(ROOT/'deployment/bundle_receipt.json')['sha256'],old_source_inputs_read_only=True,
    password_saved=False,automation_created=False,local_entry='run_all.ps1',read_only_progress_argument='-WatchOnly',
    duplicate_submission_test='Not executed: automatic approval rejected repeat submission test; source guard reviewed only',runtime_failure_retries=False)
(ROOT/'deployment/deployment_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False))
