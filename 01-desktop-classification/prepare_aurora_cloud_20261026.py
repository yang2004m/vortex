"""Prepare a portable copy only. Never imports torch or runs a model."""
from pathlib import Path
import hashlib,json,shutil,datetime,ast
WORK=Path(__file__).resolve().parent
SOURCE=Path('D:/classification/知识流程分层监督对照_20261026')
TARGET=WORK/'云端移植包_知识流程对照_20261026'/'aurora_cloud'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(8*2**20),b''):h.update(block)
    return h.hexdigest()
def write(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    assert not TARGET.exists(),'Refuse overwrite'
    assert not (SOURCE/'launch.json').exists()
    assert read(SOURCE/'review/human_cloud_pause.json')['real_successful_updates']==0
    binding=read(SOURCE/'binding.json');assert sha(SOURCE/'binding.json')=='a27bb584ab603cb3f4f85425368a8ad08d3150368bbf1f7f7480268721184efd'
    # Verify every new frozen study file, while copying no large model weights or old experiments.
    for x in binding['files']:
        if not Path(x['path']).is_absolute():
            p=SOURCE/x['path'];assert p.stat().st_size==x['bytes'] and sha(p)==x['sha256'],str(p)
    TARGET.mkdir(parents=True)
    for folder in ['data','web']:
        shutil.copytree(SOURCE/folder,TARGET/folder,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    (TARGET/'code').mkdir();(TARGET/'review').mkdir();(TARGET/'provenance').mkdir();(TARGET/'docs').mkdir()
    scripts=['shared.py','formats.py','runtime.py','run.py','gpu_preflight.py','supervise.py','audit.py','view_server.py','cpu_preflight.py','check_source.py']
    for name in scripts:shutil.copyfile(SOURCE/'code'/name,TARGET/'code'/name)
    shutil.copytree(Path(read(SOURCE/'protocol.json')['dependency_root'])/'peft',TARGET/'deps/peft',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    for name in ['cpu_preflight.json','gpu_preflight.json','freeze_receipt.json','preflight_wrapper_exit.json','human_cloud_pause.json','source_checks.json','browser_QA.json']:
        shutil.copyfile(SOURCE/'review'/name,TARGET/'provenance'/('windows_'+name))
    for name in ['protocol.json','binding.json','README.md']:
        shutil.copyfile(SOURCE/name,TARGET/'provenance'/('windows_'+name))
    shutil.copyfile(SOURCE/'code/prepare.py',TARGET/'provenance/original_data_preparation.py.txt')
    shutil.copyfile(SOURCE/'review/pilot_visual_cases.json',TARGET/'review/pilot_visual_cases.json')
    template=read(SOURCE/'protocol.json')
    template['production_root']='SET_BY_CLOUD_CONFIGURE';template['runtime_python']='SET_BY_CLOUD_CONFIGURE'
    template['dependency_root']='SET_BY_CLOUD_CONFIGURE';template['model_path']='SET_BY_CLOUD_CONFIGURE'
    template['budget']['wall_seconds_max']=24*3600
    template['authorization']='Portable preparation only. User paused local experiments; cloud model execution requires a new explicit start instruction.'
    template['prior_windows_preflight']={'synthetic_successful_updates':3,'synthetic_generation_calls':1,'real_updates':0,
        'not_a_cloud_GPU_validation':True,'scope':'Kept in provenance; no local checkpoint or preflight PASS is reused as a cloud PASS.'}
    template['cloud_preflight_scope']='At most3 NEW synthetic successful updates after a further cloud start instruction; report cumulative prior Windows3 plus cloud count separately.'
    template['portability']='Same training task and math; cross-platform/hardware bitwise equality is not asserted. CPU input equality and target-GPU validation required.'
    write(TARGET/'protocol.template.json',template)
    changes=[]
    for name in ['run.py','supervise.py','gpu_preflight.py']:
        file=TARGET/'code'/name;old=file.read_text(encoding='utf-8');new=old.replace('fits_12h_by_worst_length_estimate','fits_authorized_wall_budget')
        new=new.replace('fits_12h', 'fits_authorized_wall').replace('12h total','authorized wall total')
        file.write_text(new,encoding='utf-8');changes.append({'file':'code/'+name,'scope':'Budget field naming generalized to configured24h only','parent_sha256':sha(SOURCE/'code'/name),'cloud_sha256':sha(file)})
    cpu=TARGET/'code/cpu_preflight.py';old=cpu.read_text(encoding='utf-8')
    new=old.replace("dump(ROOT/'data/input_manifest.json',{'arms':arms,'development':development},new=True)",
        "assert read(ROOT/'data/input_manifest.json') == {'arms':arms,'development':development}, 'Cloud CPU inputs differ from frozen source; stop, do not silently rebaseline'")
    assert new!=old;cpu.write_text(new,encoding='utf-8');changes.append({'file':'code/cpu_preflight.py','scope':'Compare existing input manifest; never overwrite it'})
    assert sha(TARGET/'code/runtime.py')==sha(SOURCE/'code/runtime.py')
    assert sha(TARGET/'data/input_manifest.json')==sha(SOURCE/'data/input_manifest.json')
    write(TARGET/'provenance/portability_changes.json',{'source_root':str(SOURCE),'source_binding_sha256':sha(SOURCE/'binding.json'),
        'changes':changes,'runtime_math_byte_identical':True,'all_data_byte_identical':True,'new_model_calls':0,
        'automatic_correctness_scoring':False,'user_pause_applied':True})
    for p in (TARGET/'code').glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    print(json.dumps({'state':'PORTABLE_COPY_PREPARED','root':str(TARGET),'data_files':len(list((TARGET/'data').rglob('*'))),
        'new_model_calls':0,'real_updates':0},ensure_ascii=True))

if __name__=='__main__':main()
