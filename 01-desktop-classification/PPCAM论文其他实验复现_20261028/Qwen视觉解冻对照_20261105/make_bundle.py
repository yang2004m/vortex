from pathlib import Path
import tarfile,gzip,io,json,hashlib,shutil
from protocol import ROOT,rows,write,sha
def main():
    bundle=ROOT/'deployment';bundle.mkdir(exist_ok=True)
    write(ROOT/'plan.json',rows())
    sources=sorted(ROOT.glob('*.py'))+[ROOT/'plan.json']
    write(ROOT/'code_manifest.json',{p.name:sha(p) for p in sources})
    files=sources+[ROOT/'code_manifest.json']
    raw=io.BytesIO()
    with tarfile.open(fileobj=raw,mode='w') as t:
        for p in files:
            data=p.read_bytes();member=tarfile.TarInfo(p.name);member.size=len(data);member.mode=0o644;member.mtime=0;t.addfile(member,io.BytesIO(data))
    packed=gzip.compress(raw.getvalue(),mtime=0);digest=hashlib.sha256(packed).hexdigest();name='qwen_unfreeze_'+digest[:16]+'.tar.gz'
    archive=bundle/name
    if archive.exists():assert archive.read_bytes()==packed
    else:archive.write_bytes(packed)
    boot=bundle/('bootstrap_'+digest[:16]+'.py')
    if boot.exists():assert boot.read_bytes()==(ROOT/'remote_bootstrap.py').read_bytes()
    else:boot.write_bytes((ROOT/'remote_bootstrap.py').read_bytes())
    result=dict(archive=str(archive),archive_name=name,sha256=digest,bootstrap=str(boot),bootstrap_name=boot.name,
        code_manifest_sha256=sha(ROOT/'code_manifest.json'),jobs=27,expected_formal_updates=189540)
    write(bundle/'bundle_receipt.json',result);print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
