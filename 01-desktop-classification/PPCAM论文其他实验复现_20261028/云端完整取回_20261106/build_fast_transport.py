from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parent
s=(ROOT/'retrieve_and_verify.py').read_text(encoding='utf-8')
changes=[
 ("REMOTE='/root/autodl-tmp/cloud_backup_export_20261106/export_remote.py'","REMOTE='/root/autodl-tmp/cloud_backup_export_20261106/stream_zstd.py'"),
 ("['ssh','-T'","['ssh','-T','-c','aes128-gcm@openssh.com'"),
 ('aurora_cloud_complete_20261106.tar.gz','aurora_cloud_complete_20261106.tar.zst'),
 ('f"\'{PY}\' -B \'{REMOTE}\' stream --offset {offset}"','f"set -o pipefail; \'{PY}\' -B \'{REMOTE}\' | /root/miniconda3/bin/zstd -T4 -1 -c"'),
 ("offset=partial.stat().st_size if partial.exists() else 0;mode='ab' if offset else 'xb';start=time.monotonic()","assert not partial.exists(),'Partial Zstandard archive preserved; inspect before retry'; offset=0;mode='xb';start=time.monotonic()"),
 ("with tarfile.open(archive,'r|gz') as tf:","decompress=subprocess.Popen(['C:/Users/DeepLearningGroup/anaconda3/Library/bin/zstd.exe','-d','-c',str(archive)],stdout=subprocess.PIPE,stderr=None)\n    with tarfile.open(fileobj=decompress.stdout,mode='r|') as tf:"),
 ("    assert seen==set(lookup)","    decompress.stdout.read();assert decompress.wait()==0,'Zstandard checksum/decompression failed'\n    assert seen==set(lookup)"),
 ("ROOT/'retrieve_and_verify.py',ROOT/'export_remote.py'","Path(__file__),ROOT/'export_remote.py',ROOT/'stream_zstd.py'"),
 ("code_sha256=sha(Path(__file__))","code_sha256=sha(Path(__file__)),archive_format='tar+zstd; SHA256 per original file'"),
 ("local_old_files_deleted=[]","local_old_files_deleted=[],previous_gzip_partial_retained=True"),
]
for old,new in changes:
    assert old in s,old;s=s.replace(old,new)
ast.parse(s)
(ROOT/'retrieve_zstd_and_verify.py').write_text(s,encoding='utf-8')
print('FAST_TRANSPORT_CODE_VALID')
