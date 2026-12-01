from pathlib import Path
import io,tarfile,gzip,hashlib,json
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    sources=sorted(ROOT.glob('*.py'))
    manifest={p.name:sha(p) for p in sources};raw=json.dumps(manifest,sort_keys=True,indent=2).encode()
    (ROOT/'fast_code_manifest.json').write_bytes(raw)
    buffer=io.BytesIO()
    with tarfile.open(fileobj=buffer,mode='w') as t:
        for p in sources+[ROOT/'fast_code_manifest.json']:
            content=p.read_bytes();m=tarfile.TarInfo(p.name);m.size=len(content);m.mode=0o644;m.mtime=0;t.addfile(m,io.BytesIO(content))
    data=gzip.compress(buffer.getvalue(),mtime=0);h=hashlib.sha256(data).hexdigest();out=ROOT/'deployment';out.mkdir(exist_ok=True)
    archive=out/('qwen_fast_'+h[:16]+'.tar.gz');archive.write_bytes(data)
    bootstrap=out/('bootstrap_fast_'+h[:16]+'.py');bootstrap.write_bytes((ROOT/'remote_bootstrap.py').read_bytes())
    receipt=dict(archive=str(archive),archive_name=archive.name,bootstrap=str(bootstrap),bootstrap_name=bootstrap.name,sha256=h)
    (out/'bundle_receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__':main()
