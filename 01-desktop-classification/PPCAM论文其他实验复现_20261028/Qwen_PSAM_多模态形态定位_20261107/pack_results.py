from pathlib import Path
import argparse,tarfile,json
from mm.common import ROOT,read,write,sha
from mm.pipeline import run_path
p=argparse.ArgumentParser();p.add_argument('--run');a=p.parse_args();run=run_path(a.run)
assert read(run/'queue_status.json')['status']=='COMPLETE','Pack only complete delivered experiments.'
out=ROOT/(run.name+'_results.tar.gz');assert not out.exists(),'Archive exists; verify it rather than overwrite.'
files=[f for f in run.rglob('*') if f.is_file()];manifest={str(f.relative_to(ROOT)):sha(f) for f in files}
write(run/'result_file_manifest.json',manifest)
with tarfile.open(out,'w:gz',compresslevel=1) as tar:
    for f in sorted(run.rglob('*')):
        if f.is_file():tar.add(f,arcname=str(f.relative_to(ROOT)),recursive=False)
    for f in [ROOT/'prompts.json',ROOT/'code_manifest.json',ROOT/'asset_manifest.json',ROOT/'text_cache/receipt.json',ROOT/'prepared/preparation_receipt.json']:
        tar.add(f,arcname=str(f.relative_to(ROOT)),recursive=False)
write(ROOT/(out.name+'.receipt.json'),dict(status='PASS',path=str(out),bytes=out.stat().st_size,sha256=sha(out)))
print(out)
