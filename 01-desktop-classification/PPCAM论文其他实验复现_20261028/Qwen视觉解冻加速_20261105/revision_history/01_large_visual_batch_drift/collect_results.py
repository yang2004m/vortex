from pathlib import Path
import hashlib,json,tarfile
ROOT=Path(__file__).resolve().parent
def main():
    root=ROOT/'downloaded_results';a=root/'results_compact.tar.gz';r=json.loads((root/'results_archive_receipt.json').read_text())
    assert a.stat().st_size==r['bytes'] and hashlib.sha256(a.read_bytes()).hexdigest()==r['sha256'];out=root/'verified'
    if out.exists():print('Existing verified results retained:',out);return
    out.mkdir(exist_ok=False)
    with tarfile.open(a) as t:
        for m in t.getmembers():
            assert m.isfile() and len(Path(m.name).parts)==1 and m.name not in ('.','..')
            (out/m.name).write_bytes(t.extractfile(m).read())
    seal=json.loads((out/'export_receipt.json').read_text())
    for name,h in seal['sha256'].items():assert hashlib.sha256((out/name).read_bytes()).hexdigest()==h
    print('VERIFIED:',out/'index.html')
if __name__=='__main__':main()
