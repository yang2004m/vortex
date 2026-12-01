import argparse,hashlib,tarfile,os,subprocess,sys
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('--archive',required=True);p.add_argument('--sha256',required=True);p.add_argument('--destination',required=True);p.add_argument('--base',required=True);p.add_argument('--original',required=True);p.add_argument('--train',action='store_true');a=p.parse_args()
    archive=Path(a.archive);dest=Path(a.destination);assert hashlib.sha256(archive.read_bytes()).hexdigest()==a.sha256
    with tarfile.open(archive,'r:gz') as t:
        members=t.getmembers();assert all(m.isfile() and len(Path(m.name).parts)==1 and m.name not in ('.','..') for m in members)
        seal=t.extractfile('fast_code_manifest.json').read()
        if dest.exists():assert (dest/'fast_code_manifest.json').read_bytes()==seal,'Existing source differs; no overwrite'
        else:
            dest.mkdir(exist_ok=False)
            for m in members:
                with (dest/m.name).open('xb') as f:f.write(t.extractfile(m).read())
    env={**os.environ,'AURORA_BASE':a.base,'AURORA_ORIGINAL':a.original,'PYTHONNOUSERSITE':'1'}
    subprocess.run([sys.executable,'-B',str(dest/'submit.py')]+(['--train'] if a.train else []),cwd=dest,env=env,check=True)
if __name__=='__main__':main()
