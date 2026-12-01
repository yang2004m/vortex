"""After the original child exits, sequential local CPU-only postprocessing.

Stops on any failure. Does not mark final/visual/independent acceptance complete.
All mutable postprocess bookkeeping remains under review.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from datetime import datetime, timezone
import audit_results_v1 as a


def now():return datetime.now(timezone.utc).isoformat()


def main():
    review=a.ROOT/'review'
    binding=a.read(review/'postprocess_binding_v1.json')
    for x in binding['files']:a.verify(x)
    receipt=review/'postprocess_status_v1.json'
    assert not receipt.exists(),'Prior postprocess state exists; retain it and explicitly review'
    status=dict(state='waiting_for_original_pipeline_exit',pid=os.getpid(),started_utc=now(),
                binding_sha256=a.EXPECTED_BINDING,steps_done=[],cuda_calls=0)
    def save():receipt.write_bytes((json.dumps(status,indent=2)+'\n').encode())
    save()
    exit_file=a.ROOT/'results/launcher_exit.json'
    while not exit_file.exists():
        time.sleep(10)
    original=a.read(exit_file)
    assert original['exit_code']==0,original
    status['original_exit']=original;save()
    env=dict(os.environ);env['PYTHONIOENCODING']='utf-8'
    commands=[['audit_results_v1.py','run'],['analyze_misses_v1.py'],
              ['make_report_figures_v1.py'],['audit_exports_v1.py']]
    for args in commands:
        status.update(state='running_'+args[0],current_started_utc=now());save()
        print(json.dumps(dict(step=args[0],state='started',utc=now())),flush=True)
        result=subprocess.run([sys.executable,'-B','-u',str(review/args[0]),*args[1:]],cwd=a.ROOT,env=env)
        if result.returncode:
            status.update(state='failed_local_postprocessing',failed_step=args[0],exit_code=result.returncode,utc=now())
            save();return result.returncode
        status['steps_done'].append(dict(script=args[0],completed_utc=now()));save()
    status.update(state='local_numeric_and_exports_done_pending_actual14view_review',completed_utc=now(),
                  independent_P2=False,visual_acceptance=False)
    save();print(json.dumps(dict(state=status['state'],utc=now())),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
