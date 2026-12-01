"""Authenticated parallel backup. Password is requested interactively and held only in RAM."""
from pathlib import Path
import concurrent.futures as cf, datetime, getpass, hashlib, io, json, os, shutil, stat, sys, tarfile, threading, time, warnings
warnings.filterwarnings('ignore',category=DeprecationWarning)
import paramiko, zstandard
ROOT=Path(__file__).resolve().parent;PROJECT=ROOT.parent;DEST=Path('D:/Aurora_Cloud_Backup_20261106');MIRROR=DEST/'mirror';PARTS=DEST/'parts'
KNOWN=PROJECT/'B方案_云端完整消融_20261104/deployment/known_hosts'
REMOTE='/root/autodl-tmp/cloud_backup_export_20261106';PY='/root/autodl-tmp/aurora_ablation_20261104/aurora_b_cloud/.venv/bin/python'
LOCK=threading.Lock();VERIFIED=set();RECEIVED=0;RESTORED=0
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def emit(state,**kw):
    v=dict(status=state,utc=utc(),destination=str(DEST),**kw);save(ROOT/'progress.json',v);print(json.dumps(v,ensure_ascii=False),flush=True)
def connect(password):
    c=paramiko.SSHClient();c.load_host_keys(str(KNOWN));c.set_missing_host_key_policy(paramiko.RejectPolicy());c.connect('connect.westc.seetacloud.com',port=38685,username='root',password=password,allow_agent=False,look_for_keys=False,timeout=30,auth_timeout=30,banner_timeout=30)
    tr=c.get_transport();tr.default_window_size=32*1024**2;tr.default_max_packet_size=128*1024;tr.set_keepalive(20);return c
def mark(name,size):
    global RESTORED
    with LOCK:assert name not in VERIFIED;VERIFIED.add(name);RESTORED+=size
def target(name):
    p=(MIRROR/name).resolve();assert p.is_relative_to(MIRROR.resolve());return p
def main():
    global RECEIVED
    raw=(ROOT/'snapshot_manifest.json').read_bytes();m=json.loads(raw);mh=hashlib.sha256(raw).hexdigest();entries={r['path']:r for r in m['entries']};regular=[r for r in m['entries'] if r['kind']=='file'];links=[r for r in m['entries'] if r['kind']=='symlink']
    assert not (DEST/'backup_receipt.json').exists(),'Completed backup retained'
    assert shutil.disk_usage(DEST).free>m['total_regular_bytes']*2+6*1024**3
    PARTS.mkdir(exist_ok=True);MIRROR.mkdir(exist_ok=True);(DEST/'SNAPSHOT_MANIFEST.json').write_bytes(raw)
    maps={'aurora_ablation_20261104':PROJECT/'B方案_云端完整消融_20261104','qwen_unfreeze_20261105':PROJECT/'Qwen视觉解冻对照_20261105','qwen_unfreeze_fast_v2_20261105':PROJECT/'Qwen视觉解冻加速_20261105'}
    reused={};sizes={}
    emit('MATCHING_EXISTING_LOCAL_FILES',source_files=len(regular),source_bytes=m['total_regular_bytes'])
    for r in regular:
        parts=Path(r['path']).parts
        if parts[0] not in maps:continue
        p=maps[parts[0]].joinpath(*parts[1:])
        if p.is_file() and p.stat().st_size==r['size'] and sha(p)==r['sha256']:reused[r['path']]=p
    missing=[r for r in regular if r['path'] not in reused];bins=[[] for _ in range(8)];loads=[0]*8
    for r in sorted(missing,key=lambda r:(-r['size'],r['path'])):
        i=min(range(8),key=lambda j:loads[j]);bins[i].append(r['path']);loads[i]+=r['size']
    plan=dict(manifest_sha256=mh,parts=[sorted(x) for x in bins],part_source_bytes=loads,reused_files=len(reused),reused_bytes=sum(entries[n]['size'] for n in reused),remote_file_bytes=sum(loads),
              strategy='Exact SHA256 local reuse plus 8 disjoint SSH streams; complete manifest unchanged')
    save(ROOT/'parallel_plan.json',plan);save(DEST/'parallel_plan.json',plan);save(ROOT/'local_reuse_sources.json',{n:str(p) for n,p in reused.items()})
    emit('PARALLEL_PLAN_READY',**{k:v for k,v in plan.items() if k!='parts'})
    password=REDACTED_VALUE('Cloud SSH password (not saved): ')
    c=connect(password)
    with c.open_sftp() as s:
        assert s.stat(REMOTE+'/manifest.json').st_size==len(raw)
        with s.open(REMOTE+'/manifest.json','rb') as f:assert hashlib.sha256(f.read()).hexdigest()==mh
        for name in ['stream_part.py','parallel_plan.json']:
            dest=REMOTE+'/'+name
            try:s.stat(dest)
            except IOError:s.put(str(ROOT/name),dest)
            else:
                with s.open(dest,'rb') as f:assert f.read()==(ROOT/name).read_bytes(),'Existing different transfer code/plan retained'
    c.close()
    # All reused bytes are independently copied to D:, and archived there as a self-contained recovery part.
    def reuse():
        ar=PARTS/'reused_local.tar.zst';assert not ar.exists()
        with ar.open('xb') as f,zstandard.ZstdCompressor(level=1,threads=2).stream_writer(f,closefd=False) as z,tarfile.open(fileobj=z,mode='w|',format=tarfile.PAX_FORMAT) as t:
            for n,src in sorted(reused.items()):
                r=entries[n];dst=target(n);dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();h=hashlib.sha256()
                with src.open('rb') as a,dst.open('xb') as b:
                    for data in iter(lambda:a.read(8388608),b''):b.write(data);h.update(data)
                    b.flush();os.fsync(b.fileno())
                assert h.hexdigest()==r['sha256'];os.utime(dst,ns=(r['mtime_ns'],r['mtime_ns']));t.add(dst,arcname=n,recursive=False);mark(n,r['size'])
        return dict(kind='local_reuse',files=len(reused),bytes=plan['reused_bytes'],archive=str(ar),sha256=sha(ar))
    def worker(i):
        global RECEIVED
        ar=PARTS/f'remote_part_{i:02d}.tar.zst';part=ar.with_suffix(ar.suffix+'.partial');assert not ar.exists() and not part.exists()
        client=connect(password)
        try:
            stdin,stdout,stderr=client.exec_command(f"set -o pipefail; '{PY}' -B '{REMOTE}/stream_part.py' --part {i} | /root/miniconda3/bin/zstd -T2 -1 -c",timeout=None)
            stdin.close()
            with part.open('xb') as out:
                while True:
                    b=stdout.read(1024**2)
                    if not b:break
                    out.write(b)
                    with LOCK:RECEIVED+=len(b)
                out.flush();os.fsync(out.fileno())
            error=stderr.read().decode('utf-8','replace');rc=stdout.channel.recv_exit_status();assert rc==0,(i,rc,error[-3000:]);part.rename(ar)
        finally:client.close()
        seen=set()
        with ar.open('rb') as f,zstandard.ZstdDecompressor().stream_reader(f) as z,tarfile.open(fileobj=z,mode='r|') as t:
            for j,member in enumerate(t):
                if j==0:
                    a=json.loads(t.extractfile(member).read());assert member.name=='PART_METADATA.json' and a['part']==i and a['manifest_sha256']==mh;continue
                n=member.name;assert n in bins[i] and n not in seen;seen.add(n);r=entries[n];assert member.isfile() and member.size==r['size'];dst=target(n);dst.parent.mkdir(parents=True,exist_ok=True);assert not dst.exists();tmp=dst.with_name(dst.name+'.backup_partial');h=hashlib.sha256()
                with t.extractfile(member) as a,tmp.open('xb') as b:
                    for data in iter(lambda:a.read(8388608),b''):b.write(data);h.update(data)
                    b.flush();os.fsync(b.fileno())
                assert h.hexdigest()==r['sha256'],n;tmp.rename(dst);os.utime(dst,ns=(r['mtime_ns'],r['mtime_ns']));mark(n,r['size'])
            z.read()
        assert seen==set(bins[i])
        result=dict(part=i,status='PASS',files=len(seen),original_bytes=loads[i],archive_bytes=ar.stat().st_size,archive_sha256=sha(ar));save(PARTS/f'part_{i:02d}_receipt.json',result);return result
    results=[];start=time.monotonic();old_received=0;old_time=start
    with cf.ThreadPoolExecutor(max_workers=9) as pool:
        futures=[pool.submit(reuse)]+[pool.submit(worker,i) for i in range(8)]
        while futures:
            done,pending=cf.wait(futures,timeout=20,return_when=cf.FIRST_COMPLETED)
            for f in done:results.append(f.result())
            futures=list(pending);now=time.monotonic()
            with LOCK:v=dict(received_compressed_bytes=RECEIVED,files_verified=len(VERIFIED),original_bytes_verified=RESTORED)
            emit('PARALLEL_DOWNLOAD_AND_VERIFY',**v,source_bytes=m['total_regular_bytes'],completed_parts=len(results),recent_mib_s=round((RECEIVED-old_received)/max(now-old_time,1)/1024**2,2),elapsed_seconds=round(now-start,1));old_received=RECEIVED;old_time=now
    del password
    assert VERIFIED=={r['path'] for r in regular} and RESTORED==m['total_regular_bytes']
    for n in m['directories']:target(n).mkdir(parents=True,exist_ok=True)
    save(DEST/'LINUX_SYMLINK_RECORDS.json',links)
    save(DEST/'archive_parts_receipt.json',results)
    controls=DEST/'backup_control';controls.mkdir(exist_ok=True)
    for name in ['retrieve_parallel.py','export_remote.py','stream_part.py','parallel_plan.json','local_reuse_sources.json']:shutil.copyfile(ROOT/name,controls/name)
    receipt=dict(status='PASS',completed_utc=utc(),mirror=str(MIRROR),archive_parts=str(PARTS),archive_part_count=9,manifest_sha256=mh,regular_files_verified=len(VERIFIED),original_file_bytes_verified=RESTORED,
        every_regular_file_sha256_verified=True,symlinks_recorded_not_materialized=len(links),local_reuse_files=len(reused),local_reuse_bytes=plan['reused_bytes'],received_compressed_bytes=RECEIVED,archive_receipts=results,
        cloud_original_files_modified_or_deleted=False,local_old_files_deleted=[],new_encoder_forwards=0,new_task_forwards=0,new_optimizer_updates=0,password_saved=False,
        old_partial_archives_retained=[str(p) for p in DEST.glob('*.partial')],code_sha256={p.name:sha(p) for p in controls.iterdir() if p.is_file()},
        limitations=['The mirror contains every regular file in the frozen manifest. Linux symlinks are JSON records, not live Windows links.', 'External system targets of Linux environment links and provider/account configuration are outside experiment scope.', 'All 9 archive parts plus SNAPSHOT_MANIFEST.json and LINUX_SYMLINK_RECORDS.json form the full recoverable archive set.'])
    save(DEST/'backup_receipt.json',receipt);save(ROOT/'backup_receipt.json',receipt)
    (DEST/'README_备份说明.md').write_text('# 云端实验完整备份\n\nmirror是逐文件SHA256通过的完整副本，可直接读取权重、热图、配置和日志。parts包含8个云端分卷及1个本地已存在文件分卷，合起来是完整归档；不是挑选部分实验。SNAPSHOT_MANIFEST.json记录全部文件。\n\n覆盖96次消融与诊断、原27次已运行/暂停记录、加速技术失败历史、核心9次、原始图像/特征、环境版本清单及部署包。云端原始内容和本地旧实验未删除。Linux环境符号链接单独记在LINUX_SYMLINK_RECORDS.json，不直接在Windows创建；外部系统依赖不冒充已备份。\n\n备份过程中使用本地同SHA文件减少网络传输，但均已复制进D盘mirror并归入reused_local.tar.zst，后续不依赖C盘原文件。backup_receipt.json记录精确计数与每个分卷SHA256。\n',encoding='utf-8')
    emit('PASS',files_verified=len(VERIFIED),original_bytes_verified=RESTORED,archive_parts=9,free_bytes=shutil.disk_usage(DEST).free)
if __name__=='__main__':
    try:main()
    except BaseException:
        import traceback
        save(ROOT/'parallel_failure.json',dict(status='FAILED',utc=utc(),error=traceback.format_exc(),partial_files_preserved=True,cloud_unchanged=True));raise
