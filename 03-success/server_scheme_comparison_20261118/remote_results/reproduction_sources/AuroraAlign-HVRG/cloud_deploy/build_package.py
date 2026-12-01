"""Build a portable, hash-audited cloud package without credentials or model weights."""
import csv,gzip,hashlib,io,json,tarfile
from pathlib import Path
import yaml

LOCAL=Path(__file__).resolve().parents[1]
WORK=LOCAL.parent
BASE='/root/autodl-tmp/aurora_hvrg_20261115'
PROJECT=BASE+'/AuroraAlign-HVRG'
OUT=LOCAL/'cloud_deploy'/'hvrg_cloud_inputs.tar.gz'
audit=[]

def hash_file(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

def main():
 with gzip.GzipFile(filename=str(OUT),mode='wb',compresslevel=1) as compressed:
  with tarfile.open(fileobj=compressed,mode='w|') as archive:
   def add(path,arcname,data=None):
    if data is None:
     archive.add(path,arcname=arcname,recursive=False)
     audit.append(dict(path=arcname,bytes=path.stat().st_size,sha256=hash_file(path)))
    else:
     if isinstance(data,str):data=data.encode('utf-8')
     entry=tarfile.TarInfo(arcname);entry.size=len(data);entry.mode=0o644
     archive.addfile(entry,io.BytesIO(data))
     audit.append(dict(path=arcname,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
   folders=['src','experiments','configs','data','reports','results','tests']
   for folder in folders:
    for f in (LOCAL/folder).rglob('*'):
     if not f.is_file() or '__pycache__' in f.parts:continue
     relative=f.relative_to(LOCAL).as_posix()
     if relative in ['configs/paths.yaml','configs/qwen_instruct.yaml','data/manifests/region_manifest.csv']:continue
     add(f,'AuroraAlign-HVRG/'+relative)
   for name in ['README.md','requirements.txt','run_all.py','cloud_weight_manifest.json']:
    add(LOCAL/name,'AuroraAlign-HVRG/'+name)
   for f in (LOCAL/'cloud_deploy').glob('*.py'):
    add(f,'AuroraAlign-HVRG/cloud_deploy/'+f.name)
   config=yaml.safe_load((LOCAL/'configs/paths.yaml').read_text(encoding='utf-8-sig'))
   config['project']['root']=PROJECT
   for key,value in config['paths'].items():
    if key.startswith('out_'):config['paths'][key]=str(value).replace('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/AuroraAlign-HVRG',PROJECT)
   mapping=dict(old_project=BASE+'/assets/legacy',msp_project=BASE+'/assets/unused_msp',csdm_project=BASE+'/assets/unused_csdm',cdg_project=BASE+'/assets/baseline',codex_dir=BASE+'/assets/native_audit',embeddings=BASE+'/assets/embeddings',old_cache=BASE+'/assets/window_cache',old_splits=PROJECT+'/data/splits/fixed_splits.csv',inner_splits=PROJECT+'/data/splits/inner_folds.csv',qwen_src=BASE+'/assets/embedding_src',qwen_instruct=BASE+'/models/Qwen3-VL-4B',qwen_embedding=BASE+'/models/Qwen3-VL-Embedding-2B',cdg_baseline_predictions=BASE+'/assets/baseline_predictions',cdg_baseline_runs=BASE+'/assets/baseline_runs.csv',cdg_checkpoints=BASE+'/assets/E3_checkpoints')
   config['paths'].update(mapping)
   add(None,'AuroraAlign-HVRG/configs/paths.yaml',yaml.safe_dump(config,allow_unicode=True,sort_keys=False))
   generation=yaml.safe_load((LOCAL/'configs/qwen_instruct.yaml').read_text(encoding='utf-8-sig'))
   generation['model'].update(path=mapping['qwen_instruct'],quantization='none',compute_dtype='float16')
   generation['generation']['batch_size']=16
   add(None,'AuroraAlign-HVRG/configs/qwen_instruct.yaml',yaml.safe_dump(generation,allow_unicode=True,sort_keys=False))
   with (LOCAL/'data/manifests/region_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
   for row in rows:
    image=Path(row['original_image'])
    if hash_file(image)!=row['image_sha256']:raise ValueError('Image checksum mismatch')
    name=row['image_id']+image.suffix
    add(image,'assets/images/'+name)
    row['original_image']=BASE+'/assets/images/'+name
   stream=io.StringIO(newline='');writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
   add(None,'AuroraAlign-HVRG/data/manifests/region_manifest.csv',stream.getvalue())
   for scale in ['small','medium','large']:
    for suffix in ['.npy','_index.csv']:
     add(WORK/f'aurora_qwen_embedding_study/embeddings/patches/patches_{scale}{suffix}',f'assets/embeddings/patches/patches_{scale}{suffix}')
     add(WORK/f'AuroraAlign/data/cached_embeddings/neg_windows_{scale}{suffix}',f'assets/window_cache/neg_windows_{scale}{suffix}')
   for f in (WORK/'AuroraAlign-CDG/checkpoints/baseline/E3').iterdir():
    if f.suffix in ['.pt','.json']:add(f,'assets/E3_checkpoints/'+f.name)
   for f in (WORK/'AuroraAlign-CDG/results/phase0b/predictions/E3').glob('fold*_seed0.csv'):add(f,'assets/baseline_predictions/'+f.name)
   add(WORK/'AuroraAlign-CDG/results/phase0b/runs.csv','assets/baseline_runs.csv')
   for name in ['load_qwen_embedding.py','qwen3_vl_embedding_official.py','utils.py']:
    add(WORK/'aurora_qwen_embedding_study/src'/name,'assets/embedding_src/'+name)
   for model in ['Qwen3-VL-4B','Qwen3-VL-Embedding-2B']:
    for f in (WORK/model).iterdir():
     if f.is_file() and f.suffix in ['.json','.txt','.jinja'] and '.chunks.' not in f.name:
      add(f,'models/'+model+'/'+f.name)
   add(None,'deploy/package_files.json',json.dumps(audit,ensure_ascii=False,indent=2))
 sha=hash_file(OUT)
 (LOCAL/'cloud_deploy/package_summary.json').write_text(json.dumps(dict(files=len(audit),bytes=OUT.stat().st_size,sha256=sha,remote_project=PROJECT,original_images=len(rows),generation_precision='fp16 (cloud profile, separate from local NF4)',generation_batch=16),indent=2))
 print(json.dumps(dict(package=str(OUT),bytes=OUT.stat().st_size,files=len(audit),sha256=sha),indent=2))

if __name__=='__main__':main()
