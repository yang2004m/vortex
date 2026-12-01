"""Immutable package install; repeated invocation only reattaches to original submission."""
import argparse,hashlib,tarfile,json,os,subprocess,sys
from pathlib import Path
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1024**2),b''):h.update(b)
    return h.hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--sha256',required=True);p.add_argument('--destination',required=True);p.add_argument('--base',required=True);a=p.parse_args()
    archive=Path(a.archive);dest=Path(a.destination);assert sha(archive)==a.sha256,'Upload SHA mismatch'
    with tarfile.open(archive,'r:gz') as t:
        members=t.getmembers();assert all(x.isfile() and len(Path(x.name).parts)==1 and x.name not in ('.','..') for x in members)
        manifest=t.extractfile('code_manifest.json').read()
        if dest.exists():assert (dest/'code_manifest.json').read_bytes()==manifest,'Existing package differs; no overwrite or automatic retry'
        else:
            dest.mkdir(parents=False,exist_ok=False)
            for member in members:
                with (dest/member.name).open('xb') as f:f.write(t.extractfile(member).read())
    env={**os.environ,'AURORA_BASE':a.base,'PYTHONNOUSERSITE':'1'}
    subprocess.run([sys.executable,'-B',str(dest/'submit.py')],cwd=dest,env=env,check=True)
if __name__=='__main__':main()
