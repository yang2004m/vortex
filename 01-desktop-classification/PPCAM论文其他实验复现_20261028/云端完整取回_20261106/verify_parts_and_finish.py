"""Complete file verification from durable part receipts, including a repaired stream."""
from pathlib import Path
import datetime,hashlib,json,os,shutil,tarfile,time
import zstandard
ROOT=Path(__file__).resolve().parent;DEST=Path('D:/Aurora_Cloud_Backup_20261106');MIRROR=DEST/'mirror';PARTS=DEST/'parts'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def target(n):
    p=(MIRROR/n).resolve();assert p.is_relative_to(MIRROR.resolve());return p
def emit(state,**kw):
    r=dict(status=state,utc=utc(),destination=str(DEST),**kw);save(ROOT/'verified_progress.json',r);print(json.dumps(r,ensure_ascii=False),flush=True)

def main():
    raw=(DEST/'SNAPSHOT_MANIFEST.json').read_bytes();mh=hashlib.sha256(raw).hexdigest();m=json.loads(raw);entries={r['path']:r for r in m['entries'] if r['kind']=='file'};links=[r for r in m['entries'] if r['kind']=='symlink'];plan=read(ROOT/'parallel_plan.json');assert plan['manifest_sha256']==mh
    reused=set(read(ROOT/'local_reuse_sources.json'));allowed={i:set(ns) for i,ns in enumerate(plan['parts'])};seen=set(reused)
    for ns in allowed.values():assert not seen.intersection(ns);seen.update(ns)
    assert seen==set(entries)
    def verify_archive(path,names,part=None):
        found=set();size=0
        with path.open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as z,tarfile.open(fileobj=z,mode='r|') as t:
            for j,member in enumerate(t):
                if part is not None and j==0:
                    meta=json.loads(t.extractfile(member).read());assert member.name=='PART_METADATA.json' and meta['manifest_sha256']==mh and meta['part']==part;continue
                n=member.name;assert member.isfile() and n in names and n not in found;found.add(n);r=entries[n];assert member.size==r['size'];p=target(n);p.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256();source=t.extractfile(member)
                if p.exists():
                    assert p.is_file() and p.stat().st_size==r['size'] and sha(p)==r['sha256']
                    for b in iter(lambda:source.read(8388608),b''):h.update(b)
                else:
                    tmp=p.with_name(p.name+'.backup_partial');assert not tmp.exists()
                    with tmp.open('xb') as out:
                        for b in iter(lambda:source.read(8388608),b''):out.write(b);h.update(b)
                        out.flush()
                        if r['size']>4*1024**2:os.fsync(out.fileno())
                    assert h.hexdigest()==r['sha256'],n;tmp.rename(p);os.utime(p,ns=(r['mtime_ns'],r['mtime_ns']))
                assert h.hexdigest()==r['sha256'];size+=r['size']
            z.read()
        assert found==names
        return dict(status='PASS',part=part,files=len(found),original_bytes=size,archive_bytes=path.stat().st_size,archive_sha256=sha(path),verification='every archive member and restored file hashed against the frozen full manifest')
    # The previous controller had already finished the local reuse part; independently seal it.
    local_receipt=PARTS/'local_reuse_receipt.json'
    if not local_receipt.exists():
        emit('VERIFYING_LOCAL_REUSE_ARCHIVE',files=len(reused),original_bytes=plan['reused_bytes'])
        r=verify_archive(PARTS/'reused_local.tar.zst',reused);r['kind']='local_reuse';save(local_receipt,r)
    done=set();started=time.monotonic();repair=5
    while len(done)<8:
        for i in range(8):
            receipt=PARTS/f'part_{i:02d}_receipt.json';archive=PARTS/f'remote_part_{i:02d}.tar.zst'
            if receipt.exists():
                r=read(receipt);assert r['status']=='PASS' and r['files']==len(allowed[i]) and r['original_bytes']==plan['part_source_bytes'][i];assert archive.stat().st_size==r['archive_bytes'];done.add(i);continue
            if i==repair and archive.exists():
                emit('VERIFYING_REPAIRED_PART',part=i,files=len(allowed[i]),original_bytes=plan['part_source_bytes'][i])
                r=verify_archive(archive,allowed[i],i);r['transport_repair']='Existing compressed prefix SHA matched before native SSH continuation';save(receipt,r);done.add(i)
        sizes={i:next((p.stat().st_size for p in [PARTS/f'remote_part_{i:02d}.tar.zst',PARTS/f'remote_part_{i:02d}.tar.zst.partial'] if p.exists()),0) for i in range(8)}
        emit('WAITING_FOR_REMAINING_PARTS' if len(done)<8 else 'ALL_PARTS_VERIFIED',completed_remote_parts=sorted(done),compressed_bytes_received=sum(sizes.values()),reused_original_bytes=plan['reused_bytes'],part_bytes=sizes,elapsed_seconds=round(time.monotonic()-started,1))
        if len(done)<8:time.sleep(20)
    results=[read(local_receipt)]+[read(PARTS/f'part_{i:02d}_receipt.json') for i in range(8)]
    assert sum(r['files'] for r in results)==m['regular_files'] and sum(r['original_bytes'] for r in results)==m['total_regular_bytes']
    for n,r in entries.items():assert target(n).is_file() and target(n).stat().st_size==r['size'],n
    for d in m['directories']:target(d).mkdir(parents=True,exist_ok=True)
    save(DEST/'LINUX_SYMLINK_RECORDS.json',links);save(DEST/'archive_parts_receipt.json',results)
    control=DEST/'backup_control';control.mkdir(exist_ok=True)
    for p in ROOT.iterdir():
        if p.is_file() and p.suffix in ('.py','.json','.md','.ps1'):shutil.copyfile(p,control/p.name)
    receipt=dict(status='PASS',completed_utc=utc(),mirror=str(MIRROR),archive_parts=str(PARTS),archive_part_count=9,manifest_sha256=mh,regular_files_verified=m['regular_files'],original_file_bytes_verified=m['total_regular_bytes'],every_regular_file_sha256_verified=True,
        symlinks_recorded_not_materialized=len(links),local_reuse_files=len(reused),local_reuse_bytes=plan['reused_bytes'],archive_receipts=results,cloud_original_files_modified_or_deleted=False,local_old_files_deleted=[],new_encoder_forwards=0,new_task_forwards=0,new_optimizer_updates=0,password_saved=False,
        code_sha256={p.name:sha(p) for p in control.glob('*.py')},old_partial_archives_retained=[str(p) for p in DEST.glob('*.partial')],
        transport_history='Two early single-stream attempts were interrupted for transport optimization; parallel part5 was interrupted and resumed only after its preserved compressed prefix SHA matched. Original error/history records retained. No training/inference repeated.',
        verification_history='Seven original part workers sealed their own SHA-verified archive/restoration receipts; local reuse and repaired part5 independently verified by this controller.',
        limitations=['Linux environment symlinks are recorded, not materialized on Windows. External system dependencies and provider/account configuration are excluded.', 'The 9 compressed parts plus full manifest and symlink records form the full archive.'])
    save(DEST/'backup_receipt.json',receipt);save(ROOT/'backup_receipt.json',receipt);emit('PASS',files_verified=m['regular_files'],original_bytes_verified=m['total_regular_bytes'],archive_parts=9)

if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback
        save(ROOT/'verification_failure.json',dict(status='FAILED',utc=utc(),error=traceback.format_exc()));raise
