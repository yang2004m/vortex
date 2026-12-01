from pathlib import Path
import tarfile
from protocol import ROOT,read,sha
def main():
    root=ROOT/'downloaded_results';archive=root/'results_compact.tar.gz';r=read(root/'results_archive_receipt.json')
    assert archive.stat().st_size==r['bytes'] and sha(archive)==r['sha256']
    out=root/'verified'
    if out.exists():print('Existing verified results retained:',out);return
    out.mkdir(exist_ok=False)
    with tarfile.open(archive,'r:gz') as t:
        for m in t.getmembers():
            assert m.isfile() and len(Path(m.name).parts)==1
            with (out/m.name).open('xb') as f:f.write(t.extractfile(m).read())
    seal=read(out/'export_receipt.json')
    for n,h in seal['files'].items():assert sha(out/n)==h
    print('VERIFIED_RESULTS:',out/'index.html')
if __name__=='__main__':main()
