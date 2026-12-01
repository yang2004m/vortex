from __future__ import annotations
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import shutil
import time

ROOT=Path(__file__).resolve().parent

def utc():
    return datetime.now(timezone.utc).isoformat()

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(4*1024**2),b''):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def write(path,value):
    path=Path(path)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)

def append(path,value):
    with Path(path).open('a',encoding='utf-8') as f:
        f.write(json.dumps({'utc':utc(),**value},ensure_ascii=False,allow_nan=False)+'\n')
        f.flush()
        os.fsync(f.fileno())

class Budget:
    def __init__(self,run,config):
        self.run=Path(run)
        self.config=config
        self.started=read(self.run/'run_receipt.json')['started_unix']
        self.last_size_check=0
    def check(self,force=False):
        if time.time()-self.started>self.config['max_hours']*3600:
            raise RuntimeError('Wall-time budget exhausted; no automatic replay or continuation')
        if shutil.disk_usage(self.run).free<self.config['min_disk_free_gib']*1024**3:
            raise RuntimeError('Free disk guard reached')
        if force or time.monotonic()-self.last_size_check>30:
            size=sum(p.stat().st_size for p in self.run.rglob('*') if p.is_file())
            if size>self.config['max_run_gib']*1024**3:
                raise RuntimeError('Run output size budget reached')
            self.last_size_check=time.monotonic()

def validate_config(c):
    assert c['image_size']%32==0
    assert c['grid_size']==c['image_size']//32
    assert c['curriculum_group_limits'][-1]==c['train_groups']
    assert sorted(set(c['curriculum_group_limits']))==c['curriculum_group_limits']
    assert c['max_predictions_per_image']==1
    assert c['localization_iou']==0.5
    assert c['frozen_encoders'] is True
    assert min(c[k] for k in ['train_groups','validation_groups','test_groups','steps_per_stage','batch_size'])>0

def source_binding():
    files=list(ROOT.glob('*.py'))+list(ROOT.glob('*.ps1'))+[ROOT/'config.json']+list((ROOT/'generator').glob('*.py'))+list((ROOT/'generator').glob('*.json'))
    return {str(p.relative_to(ROOT)):sha(p) for p in sorted(files)}
