from pathlib import Path
import collections,hashlib,json,re
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def save(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
base=read(ROOT.parent/'B方案_云端完整消融_20261104/aurora_b_cloud/data/manifest.json')
mapping=collections.defaultdict(list)
for r in base:
    if r['domain']=='real':mapping[r['id']].append({k:r[k] for k in ('id','split','label','image_sha256')})
rows=read(ROOT/'negative_manifest.json')
for r in rows:
    match=re.search(r'N\d{8}G\d{6}',r['filename']);frame=match.group(0) if match else None
    r['frame_identifier']=frame;r['frame_identifier_matches_existing_real_data']=mapping.get(frame,[])
save(ROOT/'negative_manifest.json',rows)
receipt=read(ROOT/'preparation_receipt.json')
receipt['manifest_sha256']=hashlib.sha256((ROOT/'negative_manifest.json').read_bytes()).hexdigest()
receipt['frame_identifier_overlap_images']=sum(bool(r['frame_identifier_matches_existing_real_data']) for r in rows)
receipt['frame_identifier_overlap_by_split']={s:sum(any(x['split']==s for x in r['frame_identifier_matches_existing_real_data']) for r in rows) for s in ('train','validation','test_unboxed')}
receipt['overlap_note']='No exact image SHA match does not imply independent frames; filename frame identifiers can match resized/re-encoded training images.'
save(ROOT/'preparation_receipt.json',receipt)
print(json.dumps(receipt,ensure_ascii=False,indent=2))
