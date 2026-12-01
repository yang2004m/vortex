"""Capture the actual Python exit status for the two affected GPU arms."""
import json
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[1]
command=('import sys; sys.path.insert(0, '+repr(str(root/'code'))+'); '
         'import run_comparison; run_comparison.smoke(only_arms=["ridge_bce","cldice"])')
log=root/'checks/integration_smoke_auxiliary.log'
started=time.time()
with log.open('wb') as stream:
    result=subprocess.run([sys.executable,'-B','-c',command],stdout=stream,stderr=subprocess.STDOUT)
evidence=dict(returncode=result.returncode,log=str(log),elapsed_seconds=time.time()-started)
(root/'checks/integration_smoke_auxiliary_process.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
print(json.dumps(evidence))
sys.exit(result.returncode)
