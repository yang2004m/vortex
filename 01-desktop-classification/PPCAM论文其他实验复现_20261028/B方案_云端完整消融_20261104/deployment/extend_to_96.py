"""External conditional queue extension. Never modifies sealed package code."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def write(p, value):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, p)


def eligible(receipt, cutoff):
    return (receipt.get('status') == 'PASS'
            and receipt.get('completed') == 44 and receipt.get('total') == 44
            and dt.datetime.fromisoformat(receipt['utc']).timestamp() < cutoff)


def append_only(original, full):
    assert len(original) == 44 and len(full) == 96
    assert full[:44] == original, 'Existing jobs must be an identical prefix'
    assert len({j['job'] for j in full}) == 96
    return full[44:]


def validate_job(run, job):
    folder = run / job['job']
    exit_record = read(run / 'process_exits' / (job['job'] + '.json'))
    completion = read(folder / 'completion_receipt.json')
    training = read(folder / 'training_receipt.json')
    assert exit_record['exit_code'] == 0 and not exit_record.get('timeout', False)
    assert completion['status'] == training['status'] == 'PASS'
    assert not completion.get('fixture_only', False) and not training.get('fixture_only', False)
    assert completion['formal_training_complete'] is True
    assert read(folder / 'job.json') == job
    c = job['config']
    assert completion['source_epochs'] == c['source_epochs']
    assert completion['adapt_epochs'] == c['real_epochs']
    expected = (1536 // c['source_batch']) * c['source_epochs'] + (415 // c['real_batch']) * c['real_epochs']
    counts = training['counts']
    assert counts['optimizer_updates'] == counts['attempts_started'] == counts['attempts_completed'] == expected
    assert completion['counts'] == counts
    assert training['old_task_checkpoints_loaded'] is False
    assert (folder / 'final' / 'predictions.json').is_file()
    if c['source_epochs'] and c['real_epochs']:
        assert (folder / 'source' / 'predictions.json').is_file()
    return dict(job=job['job'], updates=expected, exit_code=0)


def main():
    import fcntl
    p = argparse.ArgumentParser()
    p.add_argument('--package', type=Path, required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--policy', type=Path, required=True)
    a = p.parse_args()
    package, run, policy_path = a.package.resolve(), a.run.resolve(), a.policy.resolve()
    assert run.parent == package / 'runs'
    policy = read(policy_path)
    cutoff = dt.datetime.fromisoformat(policy['completion_cutoff']).timestamp()
    status_path = policy_path.parent / 'extension_status.json'
    submission_path = policy_path.parent / 'extension_submission.json'
    with (policy_path.parent / 'extension_watch.lock').open('a') as single:
        fcntl.flock(single, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if submission_path.exists():
            raise RuntimeError('Already submitted; no automatic relaunch')
        write(status_path, dict(status='WAITING_FOR_44_PASS', pid=os.getpid(), policy=policy,
                                original_deadline=read(run / 'run.json')['deadline']))
        while True:
            if (run / 'pipeline_failure.json').exists():
                write(status_path, dict(status='NOT_TRIGGERED_ORIGINAL_FAILURE'))
                return
            receipt_path = run / 'suite_receipt.json'
            if receipt_path.exists():
                receipt = read(receipt_path)
                if not eligible(receipt, cutoff):
                    write(status_path, dict(status='NOT_TRIGGERED_RECEIPT_OR_CUTOFF', receipt=receipt))
                    return
                # Original wrapper retains this lock until its pipeline exits.
                package_lock = (package / 'runtime' / 'launch.lock').open('a')
                try:
                    fcntl.flock(package_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    package_lock.close()
                    time.sleep(5)
                    continue
                break
            if time.time() >= cutoff:
                write(status_path, dict(status='NOT_TRIGGERED_CUTOFF_REACHED'))
                return
            time.sleep(30)
        try:
            sys.path.insert(0, str(package))
            from experiments import plan
            from pipeline import verify_code, verify_assets
            anchor = read(run / 'run.json')
            assert verify_code() == anchor['code_sha'] == policy['package_code_fingerprint']
            assert verify_assets() == anchor['assets_sha']
            assert anchor['deadline'] == policy['original_deadline_epoch']
            assert time.time() < anchor['deadline'] - 60
            original = read(run / 'plan.json')
            full = plan('full', tuple(anchor['seeds']))
            additions = append_only(original, full)
            verified = [validate_job(run, job) for job in original]
            for job in additions:
                assert not (run / job['job']).exists()
                assert not (run / 'configs' / (job['job'] + '.json')).exists()
                assert not (run / 'process_exits' / (job['job'] + '.json')).exists()
            assert shutil.disk_usage(run).free >= 20 * 1024**3
            backup = run / 'extension_original_44'
            backup.mkdir(exist_ok=False)
            hashes = {}
            for name in ['plan.json', 'run.json', 'suite_receipt.json', 'queue_status.json']:
                src = run / name
                if src.exists():
                    shutil.copy2(src, backup / name)
                    hashes[name] = hashlib.sha256(src.read_bytes()).hexdigest()
            write(backup / 'authorization.json', dict(policy=policy, verified_original_jobs=verified, hashes=hashes))
            # These are mutable generated run records, never sealed source/config assets.
            for job in additions:
                write(run / 'configs' / (job['job'] + '.json'), job)
            write(run / 'plan.json', full)
            anchor.update(suite='full', original_suite='overnight', initial_jobs=44, added_jobs=52,
                          extension_policy=str(policy_path), budget_reset=False)
            write(run / 'run.json', anchor)
            write(run / 'suite_receipt.json', dict(status='EXTENSION_PENDING', completed=44, total=96,
                                                   original_receipt='extension_original_44/suite_receipt.json'))
            # Durable before launch: an interruption must never cause a hidden retry.
            write(submission_path, dict(status='PREPARED_NO_AUTOMATIC_RETRY', reused_jobs=44,
                                         additional_jobs=52, total=96, deadline=anchor['deadline'], policy=policy))
        finally:
            package_lock.close()
        log = package / 'launch_logs' / ('extension_96_' + time.strftime('%Y%m%d_%H%M%S') + '.log')
        env = os.environ.copy()
        env.update(PYTHONNOUSERSITE='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
        with log.open('w') as output:
            child = subprocess.Popen(['bash', 'run_all.sh', '--suite', 'full', '--hours', '12',
                                      '--continue-run', str(run)], cwd=package, env=env,
                                     stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                                     start_new_session=True)
            write(submission_path, dict(status='SUBMITTED', wrapper_pid=child.pid, log=str(log),
                                         reused_jobs=44, additional_jobs=52, total=96, deadline=anchor['deadline']))
            write(status_path, dict(status='EXTENSION_RUNNING', wrapper_pid=child.pid, log=str(log)))
            code = child.wait()
        write(policy_path.parent / 'extension_wrapper_exit.json', dict(exit_code=code, utc=dt.datetime.now(dt.timezone.utc).isoformat()))
        write(status_path, dict(status='EXTENSION_FINISHED' if code == 0 else 'EXTENSION_INCOMPLETE_OR_FAILED', exit_code=code))


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        import traceback
        if '--policy' in sys.argv:
            folder = Path(sys.argv[sys.argv.index('--policy') + 1]).resolve().parent
            write(folder / 'extension_failure.json', dict(status='FAILED_NO_AUTOMATIC_RETRY', traceback=traceback.format_exc()))
        raise
