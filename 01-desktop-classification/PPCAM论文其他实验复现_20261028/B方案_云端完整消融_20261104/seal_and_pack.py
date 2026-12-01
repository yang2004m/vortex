"""Seal portable paths/configs and tar the upload tree; no model computation."""
from pathlib import Path
import sys,json,csv,tarfile,shutil,hashlib,datetime,ast
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE/'aurora_b_cloud';sys.path.insert(0,str(ROOT))
from common import read,write,sha,utc,canonical
from experiments import configurations,plan

def main():
    assert read(HERE/'checks/cpu_selftest.json')['status']=='PASS'
    assert read(HERE/'checks/cpu_integration.json')['status']=='PASS'
    cfgs=configurations();local=read(HERE/'checks/cpu_selftest.json');counts={r['id']:r['trainable_parameters'] for r in local['configs']}
    rows=[]
    for r in cfgs:
        c=r['config'];rows.append(dict(id=r['id'],title=r['title'],category=r['category'],
            planned_updates=c['source_epochs']*96+c['real_epochs']*51,trainable_parameters_fixture=counts[r['id']],**c))
    with (ROOT/'experiments.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    write(ROOT/'experiment_contract.json',dict(status='PRESPECIFIED_NOT_TRAINED',utc=utc(),configurations=cfgs,
        suite_jobs={s:len(plan(s)) for s in ['core','overnight','full']},
        official_features_reused=True,task_initialization='fresh per configuration and seed; shared heads match',
        real_training_supervision='labels only; no boxes or masks',automatic_retry=False,automatic_resume=False,
        real_localization_F1_IoU=False,independence_claim=False))
    checks=ROOT/'checks';checks.mkdir(exist_ok=True)
    for name in ['cpu_selftest.json','cpu_integration.json','cpu_attempt01_temp_path_failure.json']:
        shutil.copyfile(HERE/'checks'/name,checks/('local_'+name))
    source=read(ROOT/'data/manifest.json');ar=np.load(ROOT/'data/targets.npz',allow_pickle=False)
    yy,xx=np.mgrid[:14,:14];valid=(xx-6.5)**2+(yy-6.5)**2<6.9**2
    pos=np.where(ar['positive'])[0];centers=(((ar['boxes'][pos,:2]+ar['boxes'][pos,2:])*.5)*14).astype(int).clip(0,13)
    invalid=int((~valid[centers[:,1],centers[:,0]]).sum())
    profile=dict(rows=len(source),synthetic=2304,real=585,target=100,synthetic_positive_center_outside_valid_grid=invalid,
        shape=[2989,2560,14,14],feature_dtype='float16',source_parent_split='3/1/1; no new independent shapes',
        target_training_frame_name_overlap=24,new_formal_training_updates=0,new_model_forwards_during_export=0)
    write(ROOT/'data/data_profile.json',profile)
    for p in ROOT.rglob('*.py'):compile(p.read_text(encoding='utf-8'),str(p),'exec')
    include=[]
    for p in ROOT.rglob('*'):
        if not p.is_file():continue
        relative=p.relative_to(ROOT)
        if any(s in ['runtime','runs','.venv','__pycache__'] for s in relative.parts):continue
        if p.name=='package_code_manifest.json':continue
        include.append(p)
    code={p.relative_to(ROOT).as_posix():sha(p) for p in include if p.suffix in ['.py','.sh','.txt'] or p.name in ['experiment_contract.json','experiments.csv','assets_receipt.json']}
    write(ROOT/'package_code_manifest.json',code);include.append(ROOT/'package_code_manifest.json')
    assets=read(ROOT/'data/assets_receipt.json')
    for k,v in assets['files'].items():assert sha(ROOT/k)==v['sha256'],k
    package_bytes=sum(p.stat().st_size for p in include);assert package_bytes<7*1024**3
    assert shutil.disk_usage(HERE).free-package_bytes>20*1024**3,'Keep at least20GiB after archive creation'
    archive=HERE/'aurora_b_cloud_20261104.tar'
    with tarfile.open(archive,'w',format=tarfile.PAX_FORMAT) as t:
        for p in sorted(include):t.add(p,arcname='aurora_b_cloud/'+p.relative_to(ROOT).as_posix(),recursive=False)
    with tarfile.open(archive,'r') as t:
        assert len(t.getmembers())==len(include)
        assert all(not x.name.startswith('/') and '..' not in Path(x.name).parts and not x.name.endswith(('.pt','.pth')) for x in t.getmembers())
    receipt=dict(status='PASS',utc=utc(),archive=str(archive),archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
        file_count=len(include),configurations=32,overnight_jobs=44,full_jobs=96,core_jobs=18,
        CPU_unit='32 configurations; canonical forward exact; loss/gradients equivalent; next checkpoint step exact',
        CPU_integration='synthetic fixture: source/adapt, source-only, no-source, source-continue, inference and report',
        local_formal_updates=0,local_gpu_forwards=0,local_encoder_forwards=0,
        CPU_discarded_updates={'first_failed_fixture':33,'successful_unit_fixture':35,'successful_flow_fixtures':12},
        cloud_GPU_Python312_Linux_run_verified=False,
        limitations=['No cloud credentials/access: real4090D/5090D checks execute on server','No promise all jobs finish by morning','No real localizationF1/IoU labels added'],
        code_fingerprint=canonical(code),source_data_profile=profile)
    write(HERE/'交付收据.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in ['limitations','source_data_profile']},ensure_ascii=False,indent=2))
if __name__=='__main__':main()
