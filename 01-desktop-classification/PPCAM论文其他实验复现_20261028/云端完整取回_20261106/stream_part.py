"""Stream one disjoint part of an immutable snapshot; CPU only."""
from pathlib import Path
import argparse, hashlib, io, json, sys, tarfile
ROOT=Path(__file__).resolve().parent
BASE=Path('/root/autodl-tmp')
def run(part):
    raw=(ROOT/'manifest.json').read_bytes();m=json.loads(raw);plan=json.loads((ROOT/'parallel_plan.json').read_text());h=hashlib.sha256(raw).hexdigest();assert h==plan['manifest_sha256']
    lut={r['path']:r for r in m['entries']};names=plan['parts'][part]
    with tarfile.open(fileobj=sys.stdout.buffer,mode='w|',format=tarfile.PAX_FORMAT) as t:
        meta=json.dumps(dict(part=part,manifest_sha256=h,files=len(names))).encode();x=tarfile.TarInfo('PART_METADATA.json');x.size=len(meta);x.mode=0o644;t.addfile(x,io.BytesIO(meta))
        for name in names:
            r=lut[name];p=BASE/name;a=p.lstat();assert a.st_mtime_ns==r['mtime_ns'] and not p.is_symlink();assert a.st_size==r['size'];x=tarfile.TarInfo(name);x.size=r['size'];x.mode=r['mode'];x.mtime=r['mtime_ns']//1000000000
            with p.open('rb') as f:t.addfile(x,f)
            b=p.stat();assert (b.st_size,b.st_mtime_ns)==(a.st_size,a.st_mtime_ns)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--part',type=int,required=True);run(p.parse_args().part)
