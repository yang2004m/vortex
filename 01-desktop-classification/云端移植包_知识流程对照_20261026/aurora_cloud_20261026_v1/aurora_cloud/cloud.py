"""Portable explicit stages. Default/help/verification never imports or runs a model."""
from pathlib import Path
import argparse, ast, datetime, hashlib, importlib.metadata, json, os, platform, shutil, sqlite3, subprocess, sys, tempfile, zipfile
ROOT=Path(__file__).resolve().parent


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*2**20),b''):h.update(b)
    return h.hexdigest()
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write_new(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    with Path(p).open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)


def verify_package():
    manifest=read(ROOT/'package_manifest.json')
    for r in manifest['files']:
        file=(ROOT/r['path']).resolve();assert file.is_relative_to(ROOT),r['path']
        assert file.stat().st_size==r['bytes'] and sha(file)==r['sha256'],r['path']
    return {'state':'PASS','files':len(manifest['files']),'manifest_sha256':sha(ROOT/'package_manifest.json'),'model_calls':0}


def check_model(model):
    manifest=read(ROOT/'data/source/model_asset_manifest.json')
    for x in manifest['entries']:
        file=model/x['name'];assert file.stat().st_size==x['bytes'] and sha(file)==x['sha256'],str(file)
    return manifest


EXPECTED={'torch':'2.5.1','torchvision':'0.20.1','numpy':'1.23.5','pillow':'10.4.0',
    'transformers':'4.57.1','tokenizers':'0.22.1','accelerate':'1.10.1',
    'bitsandbytes':'0.48.1','safetensors':'0.6.2','huggingface-hub':'0.35.3','einops':'0.8.0'}


def environment():
    assert sys.version_info[:2]==(3,10),'Use Python3.10; reproduce the tested processor/runtime family'
    installed={name:importlib.metadata.version(name) for name in EXPECTED}
    for name,v in EXPECTED.items():assert installed[name].split('+')[0]==v,(name,installed[name],v)
    assert '+cu124' in installed['torch'],'Use the official PyTorch2.5.1 CUDA12.4 wheel'
    gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'],capture_output=True,text=True)
    assert gpu.returncode==0,gpu.stderr
    return {'time':utc(),'platform':platform.platform(),'python':sys.version,'executable':sys.executable,
        'critical_packages':installed,'gpu':gpu.stdout.strip(),'model_calls':0,
        'cross_hardware_bitwise_equivalence_asserted':False}


def configure(model):
    verify_package();assert not (ROOT/'protocol.json').exists(),'Configuration already exists; never overwrite a configured run'
    assert not Path(sys.prefix).resolve().is_relative_to(ROOT),'Keep the Python environment outside the run directory, as setup.sh does'
    assert model.resolve()!=ROOT and not model.resolve().is_relative_to(ROOT),'Keep the8.9GB source model outside the run directory'
    assets=check_model(model)
    p=read(ROOT/'protocol.template.json')
    p.update(production_root=str(ROOT),runtime_python=sys.executable,dependency_root=str(ROOT/'deps'),model_path=str(model.resolve()))
    for folder in ['results','logs','review','tmp','cache/hf','cache/torch']:(ROOT/folder).mkdir(parents=True,exist_ok=True)
    write_new(ROOT/'protocol.json',p)
    write_new(ROOT/'review/configuration.json',{'time':utc(),'package_sha256':sha(ROOT/'package_manifest.json'),
        'model_id':assets['model_id'],'revision':assets['revision'],'model_files':len(assets['entries']),
        'model_SHA_verified':True,'automatic_start':False,'CPU_check_pending':True,'target_GPU_check_pending':True})
    return {'state':'CONFIGURED_NO_MODEL_EXECUTION','model_files':len(assets['entries']),'next':'python cloud.py cpu-check'}


def execute(script,*args):
    return subprocess.call([sys.executable,'-B',str(ROOT/'code'/script),*args],cwd=ROOT)


def freeze():
    verify_package();assert not (ROOT/'binding.json').exists(),'Already frozen; do not silently re-freeze'
    p=read(ROOT/'protocol.json');check_model(Path(p['model_path']))
    assert p['runtime_python']==sys.executable and p['production_root']==str(ROOT)
    for name in ['cpu_preflight','source_checks']:assert read(ROOT/'review'/f'{name}.json')['state']=='PASS'
    env=environment();write_new(ROOT/'review/environment.json',env)
    entries=[];seen=set()
    def add(file,role,relative=False):
        file=Path(file).resolve()
        if str(file) in seen:return
        seen.add(str(file));entries.append({'path':file.relative_to(ROOT).as_posix() if relative else str(file),
            'bytes':file.stat().st_size,'sha256':sha(file),'role':role})
    for x in read(ROOT/'package_manifest.json')['files']:add(ROOT/x['path'],'frozen_package',True)
    for name in ['protocol.json','package_manifest.json']:add(ROOT/name,'frozen_protocol',True)
    for x in read(ROOT/'data/source/model_asset_manifest.json')['entries']:add(Path(p['model_path'])/x['name'],'model_asset')
    add(sys.executable,'runtime_python')
    # Bind actual target-platform source/binaries after installation, never copy a Windows venv.
    for name in EXPECTED:
        dist=importlib.metadata.distribution(name)
        for item in dist.files or []:
            file=Path(dist.locate_file(item))
            if file.is_file() and '__pycache__' not in file.parts and file.suffix.lower() in ['.py','.so','.pyd','.dll']:
                add(file,'runtime_dependency')
    write_new(ROOT/'binding.json',{'time':utc(),'root':str(ROOT),'files':entries,'scope':'Portable package + configured target environment + fixed model assets'})
    write_new(ROOT/'review/freeze_receipt.json',{'state':'PASS','time':utc(),'binding_sha256':sha(ROOT/'binding.json'),
        'files':len(entries),'model_execution':False})
    return {'state':'FROZEN','files':len(entries),'binding_sha256':sha(ROOT/'binding.json'),'next':'Wait for explicit cloud start instruction before GPU preflight'}


def export_results():
    destination=ROOT.parent/('aurora_results_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')+f'_{os.getpid()}.zip')
    snapshots=[]
    with tempfile.TemporaryDirectory(prefix='review_export_',dir=ROOT/'tmp') as tmpdir:
        backups={}
        for db in (ROOT/'manual_review').glob('*.sqlite3') if (ROOT/'manual_review').exists() else []:
            backup=Path(tmpdir)/db.name
            with sqlite3.connect('file:'+str(db.resolve())+'?mode=ro',uri=True) as source,sqlite3.connect(backup) as target:
                source.backup(target)
            backups[db.resolve()]=backup
            snapshots.append({'path':db.relative_to(ROOT).as_posix(),'SHA256':sha(backup),'kind':'Consistent SQLite backup including committed WAL data'})
        with zipfile.ZipFile(destination,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as out:
            for file in sorted(ROOT.rglob('*')):
                rel=file.relative_to(ROOT)
                if not file.is_file() or any(p in ['.venv','cache','tmp','__pycache__','.git','qa'] for p in rel.parts):continue
                if file.suffix in ['.pyc','.writing'] or file.name.endswith(('-wal','-shm')):continue
                out.write(backups.get(file.resolve(),file),ROOT.name+'/'+rel.as_posix())
            out.writestr(ROOT.name+'/export_snapshot.json',json.dumps({'time':utc(),'database_snapshots':snapshots,
                'not_a_completion_claim':True,'external_model_excluded':True,'virtual_environment_excluded':True},ensure_ascii=False,indent=2))
    return {'archive':str(destination),'bytes':destination.stat().st_size,'sha256':sha(destination),
        'external_model_and_venv_excluded':True,'manual_SQLite_snapshot':True}


def main():
    ap=argparse.ArgumentParser(description='Cloud preparation is separate from explicit model execution. No command automatically chains into training.')
    ap.add_argument('command',nargs='?',default='help',choices=['help','verify-package','download-model','configure','cpu-check','freeze','preflight','train','status','serve','export'])
    ap.add_argument('--model-dir',type=Path);ap.add_argument('--confirm-start',action='store_true',help='Use only after the human explicitly asks to run on this cloud server')
    ap.add_argument('--port',type=int,default=7961);args=ap.parse_args()
    if args.command=='help':ap.print_help();return 0
    if args.command in ['preflight','train'] and not args.confirm_start:
        ap.error('Model execution is paused. Obtain a further human start instruction, then explicitly add --confirm-start. Nothing was run.')
    if args.command=='verify-package':print(json.dumps(verify_package()));return 0
    if args.command=='download-model':
        assert args.model_dir,'Specify --model-dir outside this run directory'
        verify_package();m=read(ROOT/'data/source/model_asset_manifest.json')
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=m['model_id'],revision=m['revision'],allow_patterns=[x['name'] for x in m['entries']],local_dir=args.model_dir)
        check_model(args.model_dir);print('MODEL_SHA_PASS (download only, no model execution)');return 0
    if args.command=='configure':assert args.model_dir;print(json.dumps(configure(args.model_dir)));return 0
    if args.command=='status':return execute('view_server.py','--status')
    if args.command=='serve':return execute('view_server.py','--port',str(args.port))
    if args.command=='export':
        print(json.dumps(export_results()));return 0
    assert (ROOT/'protocol.json').exists(),'Run configure with the fixed model directory first'
    if args.command=='cpu-check':
        verify_package();environment()
        assert not (ROOT/'review/cpu_preflight.json').exists(),'Preserve any previous check/failure; do not silently rerun'
        result=execute('cpu_preflight.py')
        return result if result else execute('check_source.py')
    if args.command=='freeze':print(json.dumps(freeze()));return 0
    assert (ROOT/'binding.json').exists(),'Complete CPU inputs and freeze before GPU execution'
    if args.command=='preflight':return execute('gpu_preflight.py')
    if args.command=='train':return execute('supervise.py')
    raise AssertionError('Unknown command')


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as error:
        print(f'STOPPED: {type(error).__name__}: {error}',file=sys.stderr);sys.exit(1)
