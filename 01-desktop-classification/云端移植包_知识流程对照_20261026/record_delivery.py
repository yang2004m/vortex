"""Record file delivery and continued pause; does not launch an experiment."""
from pathlib import Path
import sys,json,hashlib,datetime
TOP=Path(__file__).resolve().parent;EXPERIMENT=Path('D:/classification/知识流程分层监督对照_20261026')
sys.path.insert(0,str(EXPERIMENT/'code'))
from shared import read,dump,sha,event,utc

report=read(TOP/'打包校验.json');assert report['state']=='PASS'
archive=Path(report['archive']);assert sha(archive)==report['archive_sha256']
assert not (EXPERIMENT/'launch.json').exists()
assert read(EXPERIMENT/'review/preflight_wrapper_exit.json')['exit_code']==0
receipt={'state':'CLOUD_FILES_READY_TRAINING_PAUSED','time':utc(),'archive':str(archive),
    'archive_bytes':report['archive_bytes'],'archive_sha256':report['archive_sha256'],
    'documentation':str(TOP/'aurora_cloud/docs/云端启动说明.md'),'all_archive_files_verified':True,
    'original_data_files_byte_exact':435,'source_images':321,'CPU_portable_examples_verified':8,
    'true_training_updates':0,'true_generations':0,'prior_Windows_synthetic_updates':3,
    'new_model_calls_during_portable_preparation':0,'automatic_F1':False,'human_review_only':True,
    'Linux_installation_tested':False,'RTX4090_GPU_tested':False,
    'next_step':'Wait until human rents a cloud server and explicitly asks for environment preparation/start. No automatic training.'}
dump(EXPERIMENT/'review/cloud_package_delivery.json',receipt,new=True)
state=read(EXPERIMENT/'review/work_status.json');state.update(state=receipt['state'],time=utc(),
    cloud_package=str(archive),cloud_package_sha256=report['archive_sha256'],formal_training_started=False,
    cloud_start_requires_further_human_instruction=True)
dump(EXPERIMENT/'review/work_status.json',state)
milestones=read(EXPERIMENT/'review/milestones.json');milestones['cloud_package_delivered']={'time':utc(),
    'notified':True,'archive_sha256':report['archive_sha256']};dump(EXPERIMENT/'review/milestones.json',milestones)
event('云端移植文件已准备，训练继续暂停',real_updates=0,cloud_GPU_started=False)
dump(TOP/'交付回执.json',receipt,new=True)
dump(EXPERIMENT/'review/cloud_package_review_binding.json',{'time':utc(),'scope':'Cloud file preparation and pause records only',
    'files':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in [Path(__file__),EXPERIMENT/'review/cloud_package_delivery.json',TOP/'打包校验.json',archive]]},new=True)
print(json.dumps({'state':receipt['state'],'archive_MiB':report['archive_bytes']/2**20,'real_updates':0}))
