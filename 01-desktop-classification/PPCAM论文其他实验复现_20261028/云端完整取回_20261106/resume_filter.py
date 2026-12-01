"""Verify an already-received compressed prefix before emitting the remaining bytes."""
import argparse,hashlib,json,sys
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--offset',type=int,required=True);p.add_argument('--prefix-sha',required=True);p.add_argument('--part',type=int,required=True);a=p.parse_args()
h=hashlib.sha256();remaining=a.offset
while remaining:
    b=sys.stdin.buffer.read(min(1024**2,remaining));assert b,'Upstream ended before the preserved prefix';h.update(b);remaining-=len(b)
assert h.hexdigest()==a.prefix_sha,'Compressed prefix differs; preserved partial file was not modified'
total=a.offset
for b in iter(lambda:sys.stdin.buffer.read(1024**2),b''):sys.stdout.buffer.write(b);total+=len(b)
sys.stdout.buffer.flush()
Path(f'/root/autodl-tmp/cloud_backup_export_20261106/resume_part_{a.part:02d}_filter_receipt.json').write_text(json.dumps(dict(prefix_sha_verified=True,offset=a.offset,total_compressed_bytes=total,part=a.part)))
