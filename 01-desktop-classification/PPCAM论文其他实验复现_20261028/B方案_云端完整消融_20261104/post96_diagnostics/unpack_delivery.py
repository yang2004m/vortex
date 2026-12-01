from pathlib import Path
import tarfile,hashlib,json
ROOT=Path(__file__).resolve().parent
p=ROOT/'technical_delivery_20261105_1628.tar.gz';expected='d3bc8aac17e44317283bde6320292133680c0eeb24d3dc64472d1990f8d784ac'
assert hashlib.sha256(p.read_bytes()).hexdigest()==expected
dest=ROOT/'technical_delivery_20261105_1628';dest.mkdir(exist_ok=False)
with tarfile.open(p) as t:
    for m in t.getmembers():
        target=(dest/m.name).resolve();assert target.is_relative_to(dest.resolve()) and (m.isfile() or m.isdir())
    t.extractall(dest)
c=json.loads((dest/'remaining_completion_receipt.json').read_text())
checked=[]
for name,r in c['files'].items():
    f=dest/name
    if f.exists():assert hashlib.sha256(f.read_bytes()).hexdigest()==r['sha256'];checked.append(name)
receipt={'status':'PASS','archive_sha256':expected,'local_files_verified_against_remote_receipt':len(checked),'files_in_archive':len(list(dest.rglob('*'))),'raw_large_arrays_remain_remote':True}
(ROOT/'download_receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf-8')
print(receipt)
for name in ['synthetic_train_fit','fixed_geometry_baselines','paired_shortcut_tests','synthetic_threshold_sensitivity','decoder_route_audit','real_box_geometry']:
    obj=json.loads((dest/(name+'.json')).read_text());rr=obj.get('rows',[]);print(name,len(rr))
    if name=='synthetic_train_fit':
        for x in rr:
            if x['job'].startswith('B11_'):print(x)
    if name=='fixed_geometry_baselines':print(obj)
    if name=='decoder_route_audit':print('decoder_fallback_total',sum(x['top1_degenerate_or_invalid_fallback_count'] for x in rr))
