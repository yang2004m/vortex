"""CPU-only builder. Reads old assets; packages this independent experiment without old task weights."""
from pathlib import Path
import argparse,json,os,shutil,sys,tarfile,zipfile
from mm.common import ROOT,read,write,sha,utc

def main():
    p=argparse.ArgumentParser();p.add_argument('--full',action='store_true');p.add_argument('--prepare-only',action='store_true');a=p.parse_args()
    project=ROOT.parent;assets=project/'B方案_云端完整消融_20261104/aurora_b_cloud';source=project/'Qwen与MobileNet_人工框形态对照_20261102/runs/20261102_124204_662985/dataset'
    if (ROOT/'local_paths.json').exists():
        loc=read(ROOT/'local_paths.json');assets=Path(loc['b11_assets']);source=Path(loc['synthetic_dataset'])
    else:write(ROOT/'local_paths.json',dict(b11_assets=str(assets),synthetic_dataset=str(source)))
    assert assets.is_dir() and source.is_dir()
    from mm.prepare import prepare
    prep=prepare(assets,source)
    # Verify that the original B11 operators were vendored byte-for-byte.
    originals={'vendor/b11_model.py':assets/'model.py','reference/network_original.py':assets/'reference/network_original.py'}
    for name,original in originals.items():assert sha(ROOT/name)==sha(original)
    write(ROOT/'vendor_provenance.json',{k:dict(source=str(v),sha256=sha(v),modified=False) for k,v in originals.items()})
    if a.prepare_only:print(json.dumps(prep,ensure_ascii=False,indent=2));return
    files={}
    for name in ['data/manifest.json','data/targets.npz','data/features.npy','data/missing_features.json','data/assets_receipt.json',
                 'assets/config.json','assets/preprocessor_config.json','assets/vision.safetensors','assets/official_encoder.json']:
        files[name]=assets/name
    for r in read(assets/'data/manifest.json'):files[r['image']]=assets/r['image']
    files['provenance/synthetic_dataset/manifest.json']=source/'manifest.json'
    for f in sorted((source/'geometry').glob('*')):
        if f.suffix in ['.npz','.json']:files['provenance/synthetic_dataset/geometry/'+f.name]=f
    # Keep the small geometry provenance in the code package too, so --assets-root
    # can point to an existing B11 asset directory on the server.
    for name,f in list(files.items()):
        if name.startswith('provenance/'):
            dest=ROOT/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if dest.exists():assert sha(dest)==sha(f),'Existing provenance must not change.'
            else:shutil.copyfile(f,dest)
            files[name]=dest
    print(f'Hashing {len(files)} portable input files...',flush=True)
    asset_manifest={name:dict(bytes=f.stat().st_size,sha256=sha(f)) for name,f in sorted(files.items())}
    # The server assets root is the package itself; geometry is kept under provenance.
    write(ROOT/'asset_manifest.json',dict(schema='portable_mm_assets_v1',files=asset_manifest,total_bytes=sum(v['bytes'] for v in asset_manifest.values()),
        task_checkpoints_packaged=0,source='Read-only B11 data/encoder and original synthetic geometry',new_encoder_forwards=0,new_optimization=0))
    excluded={'runs','text_cache','target_cache','__pycache__','.venv','dist','provenance'}
    local_files=[]
    for f in sorted(ROOT.rglob('*')):
        if not f.is_file():continue
        rel=f.relative_to(ROOT)
        if any(part in excluded for part in rel.parts) or 'fixtures' in rel.parts or f.name=='local_paths.json' or f.suffix in ['.pyc','.zip','.gz']:continue
        if f.name in ['code_manifest.json','delivery_receipt.json']:continue
        if f.suffix in ['.py','.sh','.json','.md','.txt','.npz','.html','.csv']:local_files.append(f)
    code_files={str(f.relative_to(ROOT)).replace('\\','/'):sha(f) for f in local_files if f.suffix in ['.py','.sh'] or f.name in ['prompts.json','requirements.txt','asset_manifest.json','semantic_targets.npz','preparation_receipt.json','attribute_provenance.json']}
    write(ROOT/'code_manifest.json',dict(schema='mm_code_binding_v1',files=code_files))
    local_files.append(ROOT/'code_manifest.json');dist=ROOT/'dist';dist.mkdir(exist_ok=True)
    zip_path=dist/'aurora_multimodal_code.zip';assert not zip_path.exists(),'Do not overwrite a delivered package; preserve and rebuild in a new revision.'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for f in local_files:z.write(f,'aurora_multimodal/'+str(f.relative_to(ROOT)))
        for name,f in sorted(files.items()):
            if name.startswith('provenance/'):z.write(f,'aurora_multimodal/'+name)
    result=dict(status='PASS',utc=utc(),code_zip=dict(path=str(zip_path),sha256=sha(zip_path),bytes=zip_path.stat().st_size),asset_files=len(files),
        asset_bytes=sum(v['bytes'] for v in asset_manifest.values()),new_formal_updates=0,new_encoder_forwards=0,full_bundle=None)
    if a.full:
        target=dist/'aurora_multimodal_full.tar.gz';assert not target.exists()
        required=sum(v['bytes'] for v in asset_manifest.values())+2*1024**3
        assert shutil.disk_usage(dist).free>required,'Insufficient free disk for full archive; code zip is ready; no old files were deleted.'
        print('Building full server archive (data, signed vision weights, code; no old task checkpoints)...',flush=True)
        with tarfile.open(target,'w:gz',compresslevel=1) as tar:
            for f in local_files:tar.add(f,arcname='aurora_multimodal/'+str(f.relative_to(ROOT)),recursive=False)
            for name,f in sorted(files.items()):tar.add(f,arcname='aurora_multimodal/'+name,recursive=False)
        result['full_bundle']=dict(path=str(target),sha256=sha(target),bytes=target.stat().st_size)
    write(ROOT/'delivery_receipt.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
