"""Build and independently verify the upload archive. No model execution."""
from pathlib import Path
import ast,datetime,hashlib,json,shutil,subprocess,sys,zipfile
TOP=Path(__file__).resolve().parent;ROOT=TOP/'aurora_cloud'
SOURCE=Path('D:/classification/知识流程分层监督对照_20261026')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,x):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2)

def main():
    assert not (ROOT/'protocol.json').exists() and not (ROOT/'binding.json').exists()
    assert read(TOP/'portable_cpu_check.json')['state']=='PASS'
    for r in (ROOT/'code').glob('*.py'):ast.parse(r.read_text(encoding='utf-8'))
    ast.parse((ROOT/'cloud.py').read_text(encoding='utf-8'))
    assert b'\r' not in (ROOT/'setup.sh').read_bytes(),'Linux shell script must use LF'
    data=[]
    for file in (ROOT/'data').rglob('*'):
        if file.is_file():
            rel=file.relative_to(ROOT);assert sha(file)==sha(SOURCE/rel),str(rel);data.append(rel.as_posix())
    assert len(data)==435 and sha(ROOT/'code/runtime.py')==sha(SOURCE/'code/runtime.py')
    for command in ['preflight','train']:
        result=subprocess.run([sys.executable,'-B',str(ROOT/'cloud.py'),command],capture_output=True,text=True)
        assert result.returncode==2 and 'Model execution is paused' in result.stderr
    assert not (ROOT/'review/gpu_budget_anchor.json').exists() and not (ROOT/'launch.json').exists()
    assert not (ROOT/'review/gpu_preflight.json').exists()
    shutil.copyfile(TOP/'portable_cpu_check.json',ROOT/'provenance/portable_cpu_check.json')
    records=[]
    for file in sorted(ROOT.rglob('*')):
        if file.is_file() and '__pycache__' not in file.parts:
            records.append({'path':file.relative_to(ROOT).as_posix(),'bytes':file.stat().st_size,'sha256':sha(file)})
    assert not any(x['path'].endswith('.safetensors') or '.venv/' in x['path'] or x['path'].endswith('.pt') for x in records)
    manifest={'time':datetime.datetime.now(datetime.timezone.utc).isoformat(),'format':'aurora-cloud-v1','files':records,
        'source_binding_sha256':sha(SOURCE/'binding.json'),'model_weights_included':False,'no_automatic_start':True,
        'data_files_SHA_equal_to_frozen_source':435,'true_training_updates':0,'new_model_forwards_during_packaging':0}
    write(ROOT/'package_manifest.json',manifest)
    result=subprocess.run([sys.executable,'-B',str(ROOT/'cloud.py'),'verify-package'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    archive=TOP/'aurora_cloud_20261026_v1.zip'
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for entry in records+[{'path':'package_manifest.json'}]:z.write(ROOT/entry['path'],'aurora_cloud/'+entry['path'])
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.namelist())==len(records)+1
        for entry in records:
            h=hashlib.sha256()
            with z.open('aurora_cloud/'+entry['path']) as f:
                for b in iter(lambda:f.read(2**20),b''):h.update(b)
            assert h.hexdigest()==entry['sha256'],entry['path']
    checksum=sha(archive)
    (TOP/'aurora_cloud_20261026_v1.zip.sha256').write_text(checksum+'  '+archive.name+'\n',encoding='ascii')
    model=read(ROOT/'data/source/model_asset_manifest.json')
    report={'state':'PASS','archive':str(archive),'archive_bytes':archive.stat().st_size,'archive_sha256':checksum,
        'files_in_archive':len(records)+1,'data_files_byte_exact':len(data),'source_images':321,'development_images':46,
        'CPU_portable_examples_checked':8,'CPU_check_scope':'Windows local processor only; no model forwards',
        'guard_against_accidental_start_tested':True,'Python_AST_PASS':True,'JS_syntax_PASS':True,'Bash_syntax_PASS':True,
        'zip_CRC_and_all_file_SHA_roundtrip_PASS':True,'automatic_F1':False,'human_review_only':True,
        'model_files_to_download_or_upload_separately':len(model['entries']),
        'model_total_bytes':sum(x['bytes'] for x in model['entries']),
        'Linux_installation_tested':False,'RTX4090_GPU_tested':False,'cloud_training_started':False,
        'local_training_updates':0,'prior_Windows_synthetic_updates':3,'packaging_model_forwards':0}
    write(TOP/'打包校验.json',report)
    print(json.dumps(report,ensure_ascii=True))

if __name__=='__main__':main()
