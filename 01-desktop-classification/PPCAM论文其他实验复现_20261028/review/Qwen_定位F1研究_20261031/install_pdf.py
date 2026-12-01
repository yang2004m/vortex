import os,subprocess,sys
from pathlib import Path
p=Path(__file__).resolve().parent
t=p/'pdf_temp';t.mkdir(exist_ok=True)
env=dict(os.environ,TMP=str(t),TEMP=str(t),TMPDIR=str(t))
raise SystemExit(subprocess.call([sys.executable,'-m','pip','install','--no-cache-dir','--disable-pip-version-check','--target',str(p/'pdf_deps'),'pymupdf'],env=env))
