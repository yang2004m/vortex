"""Native SSH authentication stays interactive. No credentials are read, stored or logged."""
from pathlib import Path
import argparse, datetime, hashlib, json, os, shutil, subprocess, sys, tarfile, time
ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent
DEST=Path('D:/Aurora_Cloud_Backup_20261106')
REMOTE='/root/autodl-tmp/cloud_backup_export_20261106/stream_zstd.py'
PY='/root/autodl-tmp/aurora_ablation_20261104/aurora_b_cloud/.venv/bin/python'
KNOWN=PROJECT/'B方案_云端完整消融_20261104/deployment/known_hosts'
SSH=['ssh','-T','-c','aes128-gcm@openssh.com','-o','IPQoS=none','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(KNOWN),'-o','ServerAliveInterval=30','-o','ServerAliveCountMax=6','-p','38685','root@connect.westc.seetacloud.com']
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def save(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def status(v):
    v.update(utc=utc(),destination=str(DEST));save(ROOT/'progress.json',v);print(json.dumps(v,ensure_ascii=False),flush=True)

def main(verify_only=False):
    manifest_path=ROOT/'snapshot_manifest.json';m=json.loads(manifest_path.read_text(encoding='utf-8'));expected=sha(manifest_path)
    DEST.mkdir(exist_ok=True);archive=DEST/'aurora_cloud_complete_20261106.tar.zst';partial=archive.with_suffix(archive.suffix+'.partial')
    assert m['status']=='HASHED' and m['gpu_idle_verified']
    if not verify_only and not archive.exists():
        assert shutil.disk_usage(DEST).free>m['total_regular_bytes']*2+8*1024**3,'Insufficient space for archive + restored tree + 8GiB reserve'
        assert not partial.exists(),'Partial Zstandard archive preserved; inspect before retry'; offset=0;mode='xb';start=time.monotonic()
        status(dict(status='DOWNLOADING',archive_bytes_before=offset,total_source_bytes=m['total_regular_bytes'],regular_files=m['regular_files'],manifest_sha256=expected))
        with partial.open(mode) as f:
            # SSH stderr goes only to the existing interactive terminal for password authentication.
            p=subprocess.Popen(SSH+[f"set -o pipefail; '{PY}' -B '{REMOTE}' | /root/miniconda3/bin/zstd -T4 -1 -c"],stdout=f,stderr=None,stdin=None)
            while p.poll() is None:
                time.sleep(15);size=partial.stat().st_size;elapsed=time.monotonic()-start
                status(dict(status='DOWNLOADING',archive_bytes=size,received_this_attempt=size-offset,elapsed_seconds=round(elapsed,1),average_mib_s=round((size-offset)/max(elapsed,1)/1024**2,2),total_source_bytes=m['total_regular_bytes']))
            f.flush();os.fsync(f.fileno())
        assert p.returncode==0,f'SSH export failed (exit {p.returncode}); partial archive preserved, no source deleted.'
        partial.rename(archive)
    assert archive.exists(),'No complete archive to verify'
    mirror=DEST/'mirror';mirror.mkdir(exist_ok=True)
    lookup={r['path']:r for r in m['entries']};seen=set();links=[];verified=0;bytes_verified=0;start=time.monotonic();last=0
    status(dict(status='VERIFYING_AND_RESTORING',archive_bytes=archive.stat().st_size,files_expected=m['regular_files'],manifest_sha256=expected))
    decompress=subprocess.Popen(['C:/Users/DeepLearningGroup/anaconda3/Library/bin/zstd.exe','-d','-c',str(archive)],stdout=subprocess.PIPE,stderr=None)
    with tarfile.open(fileobj=decompress.stdout,mode='r|') as tf:
        first=True
        for member in tf:
            if first:
                assert member.name=='SNAPSHOT_MANIFEST.json' and member.isfile();raw=tf.extractfile(member).read();assert hashlib.sha256(raw).hexdigest()==expected
                (DEST/'SNAPSHOT_MANIFEST.json').write_bytes(raw);first=False;continue
            assert member.name in lookup and member.name not in seen,'Unexpected/duplicate archive entry: '+member.name
            r=lookup[member.name];seen.add(member.name);target=(mirror/member.name).resolve();assert target.is_relative_to(mirror.resolve()),'Unsafe archive path'
            if r['kind']=='symlink':
                assert member.issym() and member.linkname==r['target'];links.append(r);continue
            assert member.isfile() and member.size==r['size'];target.parent.mkdir(parents=True,exist_ok=True)
            part=target.with_name(target.name+'.backup_partial');assert not part.exists(),'Unfinished restored file preserved; inspect before continuing.'
            h=hashlib.sha256();f=tf.extractfile(member)
            if target.exists():
                assert target.is_file() and target.stat().st_size==r['size'] and sha(target)==r['sha256']
                while True:
                    b=f.read(8388608)
                    if not b:break
                    h.update(b)
            else:
                with part.open('xb') as out:
                    while True:
                        b=f.read(8388608)
                        if not b:break
                        out.write(b);h.update(b)
                    out.flush();os.fsync(out.fileno())
                assert h.hexdigest()==r['sha256'],'Corrupt restored file retained: '+member.name
                part.rename(target);os.utime(target,ns=(r['mtime_ns'],r['mtime_ns']))
            assert h.hexdigest()==r['sha256'];verified+=1;bytes_verified+=r['size']
            if verified-last>=2000:
                status(dict(status='VERIFYING_AND_RESTORING',files_verified=verified,files_expected=m['regular_files'],bytes_verified=bytes_verified,total_source_bytes=m['total_regular_bytes'],elapsed_seconds=round(time.monotonic()-start,1)));last=verified
    decompress.stdout.read();assert decompress.wait()==0,'Zstandard checksum/decompression failed'
    assert seen==set(lookup) and verified==m['regular_files'] and bytes_verified==m['total_regular_bytes']
    for d in m['directories']:
        p=(mirror/d).resolve();assert p.is_relative_to(mirror.resolve());p.mkdir(parents=True,exist_ok=True)
    save(DEST/'LINUX_SYMLINK_RECORDS.json',links)
    receipt=dict(status='PASS',completed_utc=utc(),archive=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),manifest_sha256=expected,
        mirror=str(mirror),regular_files_verified=verified,symlinks_recorded_not_materialized=len(links),original_file_bytes_verified=bytes_verified,
        every_regular_file_sha256_verified=True,windows_mirror_path_escape_check=True,cloud_source_modified_or_deleted=False,local_old_files_deleted=[],previous_gzip_partial_retained=True,
        code_sha256=sha(Path(__file__)),archive_format='tar+zstd; SHA256 per original file',new_encoder_forwards=0,new_task_forwards=0,new_optimizer_updates=0,
        limitations=['Linux symlinks are recorded in JSON and in the archive; they are not created as Windows symlinks.', 'External system files targeted by environment symlinks and provider/account configuration are excluded; environment package versions are preserved.'])
    save(DEST/'backup_receipt.json',receipt);save(ROOT/'backup_receipt.json',receipt)
    control=DEST/'backup_control';control.mkdir(exist_ok=True)
    for p in [Path(__file__),ROOT/'export_remote.py',ROOT/'stream_zstd.py',manifest_path]:shutil.copyfile(p,control/p.name)
    (DEST/'README_备份说明.md').write_text('# 云端实验完整取回\n\narchive为完整归档；mirror为逐文件SHA256通过的可直接读取副本。覆盖96次消融、诊断、原27次已运行/暂停记录、加速技术失败历史、核心9次及部署包。\n\nLinux环境符号链接保存在LINUX_SYMLINK_RECORDS.json和归档中，不直接在Windows创建；环境版本清单位于mirror/cloud_backup_export_20261106/environment_snapshot.json。云端原文件未修改或删除，本地旧结果也未删除。\n\n每一文件的来源、字节数、SHA256见SNAPSHOT_MANIFEST.json。正式权重含final、source_final及存在的恢复checkpoint，人工选择仍以项目原审核目录为准。\n',encoding='utf-8')
    status(dict(status='PASS',files_verified=verified,bytes_verified=bytes_verified,archive_bytes=archive.stat().st_size,free_bytes=shutil.disk_usage(DEST).free))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    try:main(a.verify_only)
    except BaseException as e:
        import traceback
        save(ROOT/'failure.json',dict(status='FAILED',utc=utc(),error=traceback.format_exc(),cloud_unchanged=True,partial_files_preserved=True));raise
