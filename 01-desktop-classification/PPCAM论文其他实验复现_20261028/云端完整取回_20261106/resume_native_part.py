from pathlib import Path
import argparse,hashlib,json,os,subprocess,time
ROOT=Path(__file__).resolve().parent;DEST=Path('D:/Aurora_Cloud_Backup_20261106/parts')
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8388608),b''):h.update(b)
    return h.hexdigest()
p=argparse.ArgumentParser();p.add_argument('--part',type=int,required=True);a=p.parse_args();assert 0<=a.part<8
part=DEST/f'remote_part_{a.part:02d}.tar.zst.partial';final=DEST/f'remote_part_{a.part:02d}.tar.zst';assert part.exists() and not final.exists();offset=part.stat().st_size;h=sha(part)
remote='/root/autodl-tmp/cloud_backup_export_20261106';py='/root/autodl-tmp/aurora_ablation_20261104/aurora_b_cloud/.venv/bin/python'
known=ROOT.parent/'B方案_云端完整消融_20261104/deployment/known_hosts'
command=f"set -o pipefail; '{py}' -B '{remote}/stream_part.py' --part {a.part} | /root/miniconda3/bin/zstd -T2 -1 -c | '{py}' -B '{remote}/resume_filter.py' --part {a.part} --offset {offset} --prefix-sha {h}"
args=['ssh','-T','-c','aes128-gcm@openssh.com','-o','IPQoS=none','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(known),'-o','ServerAliveInterval=30','-p','38685','root@connect.westc.seetacloud.com',command]
start=time.monotonic()
with part.open('ab') as f:
    process=subprocess.Popen(args,stdout=f,stdin=None,stderr=None)
    while process.poll() is None:
        time.sleep(15);r=dict(status='RESUMING_ONE_PART',part=a.part,preserved_prefix_bytes=offset,prefix_sha256=h,compressed_bytes=part.stat().st_size,elapsed=round(time.monotonic()-start,1))
        (ROOT/f'repair_progress_{a.part:02d}.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
    f.flush();os.fsync(f.fileno())
assert process.returncode==0,('Repair transfer failed; partial preserved',process.returncode)
part.rename(final)
r=dict(status='DOWNLOADED_NEEDS_FILE_VERIFICATION',part=a.part,archive_bytes=final.stat().st_size,archive_sha256=sha(final),preserved_prefix_bytes=offset)
(ROOT/f'repair_download_receipt_{a.part:02d}.json').write_text(json.dumps(r,indent=2));print(json.dumps(r),flush=True)
