from pathlib import Path
import collections,hashlib,json,re,tarfile,time
ROOT=Path(__file__).resolve().parent.parent
OUT=Path(__file__).resolve().parent
PROJECTS=['predict_boxes_all_schemes','aurora_qwen_embedding_study','AuroraAlign','AuroraAlign-SP','AuroraAlign-MSP','AuroraAlign-CSDM','AuroraAlign-CDG','AuroraAlign-HVRG','AuroraAlign-ECPR','GeoAurora-VL','GeoAurora-VL-v2','aurora_morphology_kb','aurora_vortex_grounding_kb_v0.2']
EVIDENCE=['AuroraEvidence-100','AuroraEvidence-300','AuroraEvidence-L120-100','AuroraEvidence-L120-300','AuroraEvidence-L300-100','AuroraEvidence-L300-300']
selected=set()
for name in PROJECTS:
    for p in (ROOT/name).rglob('*'):
        if not p.is_file() or any(x in p.parts for x in ['__pycache__','code_backups','viz','viz_top1']):continue
        rel=p.relative_to(ROOT).as_posix()
        if p.suffix in ['.py','.yaml','.yml','.json','.jsonl','.csv'] and p.stat().st_size<150*1024**2:
            if rel.startswith('predict_boxes_all_schemes/preds/') or rel.startswith('predict_boxes_all_schemes/results/') or rel.startswith('predict_boxes_all_schemes/reports/'):continue
            selected.add(p)
        elif p.suffix in ['.npy','.npz']:
            if '/embeddings/patches/_cache/' in rel or '/data/cache/' in rel or '/data_inference/' in rel:continue
            if name=='GeoAurora-VL-v2' and '/data/embeddings/' in rel:
                # Augmentation arrays are needed only when fitting new fold adapters.
                if 'aug' in p.name:continue
            if name=='aurora_qwen_embedding_study' and not any('/'+x+'/' in rel for x in ['text','full_images','target_crops','patches']):continue
            selected.add(p)
        elif p.suffix in ['.pt','.pth']:
            keep=bool(name=='AuroraAlign' and (re.search(r'/checkpoints/phase8/A6_f[0-4]_s[0-2]\.pt$',rel) or re.search(r'/checkpoints/phase2/P2_dual_f[0-4]_s[01]\.pt$',rel)))
            keep|=(name=='AuroraAlign-MSP' and '/checkpoints/full/A7/' in rel and '_seed0' in p.name)
            keep|=(name=='AuroraAlign-CSDM' and '/checkpoints/full/D2/' in rel and '_seed0' in p.name)
            keep|=(name=='AuroraAlign-CDG' and '/checkpoints/baseline/E3/' in rel and '_seed0' in p.name)
            keep|=(name=='GeoAurora-VL-v2' and 'E3_dual_hard_seed1' in p.name)
            keep|=(name=='predict_boxes_all_schemes' and '/cache/' in rel)
            if keep:selected.add(p)
for name in EVIDENCE:
    for p in (ROOT/name).rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(ROOT).as_posix()
        if '/results/' in rel or '/figures/' in rel or '/qa/' in rel or '/__pycache__/' in rel:continue
        if p.suffix in ['.py','.json','.npz','.pt']:
            if '/cache/' in rel and p.parent.name!='cache':continue
            selected.add(p)
# Include small raw-image sets used for historic renderers; paths in tables are remapped later.
for base in ['data/真实图片与人工框_150张_20261111','data/0']:
    for p in (ROOT/base).rglob('*'):
        if p.is_file() and p.suffix.lower() in ['.jpg','.jpeg','.png','.json','.csv']:selected.add(p)
rows=[];seen={};started=time.time();totals=collections.Counter()
with tarfile.open(OUT/'history_inputs.tar.gz','w:gz',compresslevel=3) as tar:
    for i,p in enumerate(sorted(selected)):
        rel=p.relative_to(ROOT).as_posix();size=p.stat().st_size
        data=p.read_bytes();sha=hashlib.sha256(data).hexdigest();totals[rel.split('/')[0]]+=size
        rows.append({'path':rel,'bytes':size,'sha256':sha})
        if sha in seen:
            info=tarfile.TarInfo(rel);info.type=tarfile.LNKTYPE;info.linkname=seen[sha];tar.addfile(info)
        else:tar.add(p,arcname=rel,recursive=False);seen[sha]=rel
        if i%1000==0:print('PACK',i,len(selected),flush=True)
(OUT/'history_file_manifest.json').write_text(json.dumps({'files':rows,'project_MB':{k:round(v/1024**2,2) for k,v in totals.items()},'archive_bytes':(OUT/'history_inputs.tar.gz').stat().st_size},ensure_ascii=False,indent=2),encoding='utf-8')
print('DONE',len(rows),'archive_MB',round((OUT/'history_inputs.tar.gz').stat().st_size/1024**2,1),'seconds',round(time.time()-started),flush=True)
