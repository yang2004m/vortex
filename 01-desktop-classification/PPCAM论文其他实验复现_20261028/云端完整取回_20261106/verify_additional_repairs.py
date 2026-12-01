"""Seal two interrupted transport parts after prefix-verified native SSH continuation."""
from pathlib import Path
import datetime,hashlib,json,os,tarfile,time,traceback
import zstandard
ROOT=Path(__file__).resolve().parent;DEST=Path('D:/Aurora_Cloud_Backup_20261106');PARTS=DEST/'parts';MIRROR=DEST/'mirror'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,indent=2),encoding='utf-8')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
try:
    manifest=read(DEST/'SNAPSHOT_MANIFEST.json');mh=sha(DEST/'SNAPSHOT_MANIFEST.json');plan=read(ROOT/'parallel_plan.json');assert plan['manifest_sha256']==mh
    entries={r['path']:r for r in manifest['entries'] if r['kind']=='file'}
    pending={2,4}
    while pending:
        for part in sorted(pending.copy()):
            path=PARTS/f'remote_part_{part:02d}.tar.zst';receipt=PARTS/f'part_{part:02d}_receipt.json'
            if receipt.exists():
                assert read(receipt)['status']=='PASS';pending.remove(part);continue
            if not path.exists():continue
            names=set(plan['parts'][part]);found=set();size=0
            with path.open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as z,tarfile.open(fileobj=z,mode='r|') as t:
                for j,m in enumerate(t):
                    if j==0:
                        meta=json.loads(t.extractfile(m).read());assert m.name=='PART_METADATA.json' and meta['manifest_sha256']==mh and meta['part']==part;continue
                    n=m.name;assert m.isfile() and n in names and n not in found;found.add(n);r=entries[n];assert m.size==r['size']
                    dest=(MIRROR/n).resolve();assert dest.is_relative_to(MIRROR.resolve());dest.parent.mkdir(parents=True,exist_ok=True)
                    h=hashlib.sha256();source=t.extractfile(m)
                    if dest.exists():
                        assert dest.is_file() and dest.stat().st_size==r['size'] and sha(dest)==r['sha256']
                        for b in iter(lambda:source.read(8388608),b''):h.update(b)
                    else:
                        tmp=dest.with_name(dest.name+'.backup_partial');assert not tmp.exists()
                        with tmp.open('xb') as out:
                            for b in iter(lambda:source.read(8388608),b''):out.write(b);h.update(b)
                            out.flush()
                            if r['size']>4*1024**2:os.fsync(out.fileno())
                        assert h.hexdigest()==r['sha256'];tmp.rename(dest);os.utime(dest,ns=(r['mtime_ns'],r['mtime_ns']))
                    assert h.hexdigest()==r['sha256'];size+=r['size']
                z.read()
            assert found==names and size==plan['part_source_bytes'][part]
            save(receipt,dict(status='PASS',part=part,files=len(found),original_bytes=size,archive_bytes=path.stat().st_size,archive_sha256=sha(path),
                 verification='Every member hashed against original frozen manifest after existing prefix verified continuation; no source mutations'))
            pending.remove(part)
        save(ROOT/'additional_repairs_verification_status.json',dict(status='WAITING' if pending else 'PASS',pending=sorted(pending),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        if pending:time.sleep(20)
except BaseException:
    save(ROOT/'additional_repairs_verification_failure.json',dict(status='FAILED_NO_RETRY',error=traceback.format_exc()));raise
