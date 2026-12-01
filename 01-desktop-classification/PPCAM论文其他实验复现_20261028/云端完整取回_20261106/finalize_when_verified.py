"""One-shot completion of the already-running backup; no training or SSH submission."""
from pathlib import Path
import datetime
import json
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent


def save(obj):
    obj['utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (ROOT / 'finalization_watch_status.json').write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


try:
    if (ROOT / 'final_delivery_receipt.json').exists():
        assert json.loads((ROOT / 'final_delivery_receipt.json').read_text(encoding='utf-8'))['status'] == 'PASS'
        save({'status': 'ALREADY_COMPLETED_NO_REPEAT'})
    else:
        save({'status': 'WAITING_FOR_EXISTING_FILE_VERIFIER', 'new_transfers': 0, 'new_training': 0})
        while not (ROOT / 'backup_receipt.json').exists():
            if (ROOT / 'verification_failure.json').exists():
                raise RuntimeError('Existing verification failed; originals and partials preserved, no retry')
            time.sleep(20)
        receipt = json.loads((ROOT / 'backup_receipt.json').read_text(encoding='utf-8'))
        assert receipt['status'] == 'PASS' and receipt['every_regular_file_sha256_verified'] is True
        save({'status': 'FINALIZING_VERIFIED_BACKUP'})
        with (ROOT / 'finalization_stdout.log').open('xb') as out, (ROOT / 'finalization_stderr.log').open('xb') as err:
            result = subprocess.run([sys.executable, '-B', str(ROOT / 'finalize_backup.py')], stdout=out, stderr=err)
        assert result.returncode == 0, 'Final indexing failed; see finalization_stderr.log; no retry'
        assert json.loads((ROOT / 'final_delivery_receipt.json').read_text(encoding='utf-8'))['status'] == 'PASS'
        save({'status': 'PASS', 'report': str(ROOT / '取回完成报告.md')})
except BaseException:
    save({'status': 'FAILED_NO_AUTOMATIC_RETRY', 'error': traceback.format_exc()})
    raise
