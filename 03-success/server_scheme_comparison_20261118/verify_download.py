import hashlib,json,tarfile,time
from pathlib import Path
ROOT=Path(__file__).resolve().parent;dest=ROOT/'remote_results';dest.mkdir(exist_ok=True)
with tarfile.open(ROOT/'all_results.tar.gz','r:gz') as tar:tar.extractall(dest,filter='data')
m=json.loads((dest/'result_manifest.json').read_text(encoding='utf-8'));total=0
for row in m['files']:
    p=(dest/row['path']).resolve();assert p.is_relative_to(dest.resolve()) and p.is_file()
    assert p.stat().st_size==row['bytes'];h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    assert h.hexdigest()==row['sha256'],row['path'];total+=p.stat().st_size
result={'verified_files':len(m['files']),'verified_bytes':total,'all_files_match':True,'verified_epoch':time.time(),'archive':str(ROOT/'all_results.tar.gz'),'extracted_results':str(dest)}
(ROOT/'local_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
