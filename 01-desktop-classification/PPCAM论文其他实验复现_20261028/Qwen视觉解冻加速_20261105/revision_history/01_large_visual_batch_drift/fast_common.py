from pathlib import Path
import os,sys,json,hashlib,datetime
ROOT=Path(__file__).resolve().parent
ORIGINAL=Path(os.environ.get('AURORA_ORIGINAL',ROOT.parent/'Qwen视觉解冻对照_20261105')).resolve()
os.environ.setdefault('AURORA_BASE',str(ROOT.parent/'B方案_云端完整消融_20261104/aurora_b_cloud'))
sys.path.insert(0,str(ORIGINAL))
import protocol as original
BASE=original.BASE
read=original.read;write=original.write;sha=original.sha;utc=original.utc;seed=original.seed;digest=original.digest
def verify():
    original.code_seal()
    for n,h in read(ROOT/'fast_code_manifest.json').items():assert sha(ROOT/n)==h,'Changed acceleration source: '+n
    return dict(original_code=sha(ORIGINAL/'code_manifest.json'),fast_code=sha(ROOT/'fast_code_manifest.json'))
def selected():return [c for c in original.rows() if c['id'] in ('U0','U3','U6')]
