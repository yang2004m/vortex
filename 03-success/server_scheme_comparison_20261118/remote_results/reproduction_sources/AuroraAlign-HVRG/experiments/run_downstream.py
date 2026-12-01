"""The old open-ended row-count watcher is replaced by the dependency-aware runner."""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
 subprocess.run([sys.executable,str(ROOT/'run_all.py'),'--from','quality'],cwd=ROOT,check=True)
