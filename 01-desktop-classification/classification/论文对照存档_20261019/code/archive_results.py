"""Build a content-signed paper snapshot without changing any prior output."""
from pathlib import Path
from datetime import datetime,timezone
import csv
import hashlib
import json
import shutil
import sys
import zipfile
sys.dont_write_bytecode=True
from recompute_iou_tables import analyze

ROOT=Path(__file__).absolute().parent.parent
PARENT=ROOT.parent
DIAG=PARENT/'真实定位瓶颈诊断_20261019'
REPLAY=PARENT/'几何回放迁移对照_20261019'


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4<<20),b''):h.update(b)
    return h.hexdigest()


def put(path,data):
    p=ROOT/path;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        assert p.read_bytes()==data,'Existing archive artifact differs: '+str(p)
    else:p.write_bytes(data)
    return p


def save(path,value):
    return put(path,(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8'))


def copy(source,dest,expected=None):
    src=Path(source);h=sha(src)
    if expected is not None:assert h==expected,str(src)
    p=ROOT/dest;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert sha(p)==h,str(p)
    else:shutil.copy2(src,p)
    assert sha(p)==h,str(p)
    return dict(source=str(src),archive_path=str(p.relative_to(ROOT)),sha256=h,bytes=p.stat().st_size)


def table(name,rows):
    import io
    buf=io.StringIO(newline='');keys=list(dict.fromkeys(k for r in rows for k in r))
    w=csv.DictWriter(buf,fieldnames=keys);w.writeheader()
    for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()})
    put('paper_tables/'+name,b'\xef\xbb\xbf'+buf.getvalue().encode('utf-8'))


def main():
    now=datetime.now(timezone.utc).isoformat()
    existing=ROOT/'archive_receipt.json'
    if existing.exists():
        receipt=json.loads(existing.read_text('utf-8'))
        assert sha(ROOT/receipt['zip_file'])==receipt['zip_sha256']
        print('Already archived; ZIP signature verified.');return
    source_manifest=json.loads((DIAG/'results/reproduction_manifest.json').read_text('utf-8'))
    copied=[]
    for item in source_manifest['files']:
        src=Path(item['path']);assert src.stat().st_size==item['bytes']
        copied.append(copy(src,Path('snapshot/diagnostic')/src.relative_to(DIAG),item['sha256']))
    copied.append(copy(DIAG/'results/reproduction_manifest.json','snapshot/diagnostic/results/reproduction_manifest.json'))
    selected=['results/oof_records.json','results/summary.json','results/binding.json','results/project_status.json',
              'review/local_acceptance.json','protocol.json','results/reproduction_manifest.json']
    for rel in selected:copied.append(copy(REPLAY/rel,Path('snapshot/formal_results')/Path(rel).name))
    copied.append(copy(REPLAY/'data/legacy39.json','snapshot/legacy39.json'))
    records=json.loads((ROOT/'snapshot/formal_results/oof_records.json').read_text('utf-8'))['records']
    images={r['id']:r for r in records}
    assert len(records)==234 and len(images)==39
    image_index=[]
    for image_id,r in sorted(images.items()):
        dst=Path('snapshot/images')/(image_id+Path(r['image_path']).suffix.lower())
        image_index.append(copy(r['image_path'],dst,r['image_sha256']))
    save('snapshot/image_index.json',image_index)
    summary=json.loads((ROOT/'snapshot/formal_results/summary.json').read_text('utf-8'))
    weights=[]
    for f in summary['finals']:
        assert sha(f['path'])==f['sha256']
        weights.append(dict(fold=f['fold'],seed=f['seed'],original_path=f['path'],sha256=f['sha256'],bytes=Path(f['path']).stat().st_size,embedded_in_zip=False))
    save('snapshot/model_weight_index.json',dict(weights=weights,retention='All nine actual final model files verified and retained at their original frozen locations; this compact ZIP does not embed model/training caches.'))
    result=analyze(records)
    # Verify the official IoU=.5 counts against frozen training outputs.
    for row in summary['seed_metrics']:
        rr=next(m for m in result['seed_iou_metrics'] if m['arm']==row['arm'] and m['seed']==row['seed'] and m['strict_iou_threshold']==.5)
        assert (rr['tp'],rr['fp'],rr['fn'])==(row['tp'],row['fp'],row['fn'])
        assert abs(rr['f1']-row['f1'])<1e-12
    save('paper_tables/recomputed_results.json',result)
    for key in ('seed_iou_metrics','mean_iou_metrics','prediction_geometry','per_prediction_iou_matches','candidate_center_diagnostics'):
        table(key+'.csv',result[key])
    save('snapshot/source_file_index.json',copied)
    put('README.md',('''# 论文对照存档：相同预测在不同IoU下的表现

本存档保留当前几何回放实验、旧G1对照及最新定位瓶颈诊断；不修改任何原结果。

- 同一批234条OOF图像记录：两臂×3微调seed×39图，45个既有框/seed/arm。
- 固定score>=0.30、NMS0.30，分别按严格IoU>0.10/0.20/0.30/0.40/0.50/0.60/0.70/0.75/0.80/0.90重算，一对一匹配。
- 保存每个预测的原坐标、宽高比例、面积比例、中心偏移、每IoU的匹配结果；IoU受位置和尺度共同影响，不能当作纯框大小指标。
- 保存原39图的字节副本、既有GT、逐图预测JSON、源CSV、报告、图PNG/PDF/SVG和真实彩色/灰度观察记录。
- 正式主结果仍是IoU>0.50的58.89%；较宽松IoU>0.30为66.15%。改变评分标准不能写成模型改进。

`paper_tables/mean_iou_metrics.csv`用于论文IoU敏感性图；`prediction_geometry.csv`用于框大小/中心偏差分析；`per_prediction_iou_matches.csv`用于查某个框在不同标准下为何计对/计错。

使用 `D:/CodexEnvs/classification/python.exe -B code/recompute_iou_tables.py` 可仅凭本存档重算上述表，不需要GPU、checkpoint或原始目录。该命令只校验，不覆盖表。

ZIP是定位结果与图件的独立复查包，不是完整训练数据/权重备份。9个final权重已核验SHA并继续保留原只读路径，索引在 `snapshot/model_weight_index.json`；完整合成训练缓存和其他原始训练数据继续保留原项目路径。

本次39图为历史、已反复查看的日期组内部探索，原框非新增专家确认，只有阳性图；三seed共享同一预训练来源。不能当独立物理事件/外部盲测，也不能证明普通极光场景误报已受控。此次补充为同作者复核，未新增独立P2。

`candidate_center_diagnostics.csv`的原始top10中心覆盖仅是低分候选的乐观诊断，包含大量干扰；不是模型已达到的召回率。
''').encode('utf-8'))
    files=[]
    for p in sorted(ROOT.rglob('*')):
        if p.is_file() and p.name not in ('archive_manifest.json','archive_receipt.json') and p.suffix!='.zip':
            files.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p),bytes=p.stat().st_size))
    save('archive_manifest.json',dict(created_utc=now,files=files,entries=len(files),manifest_excludes_itself=True,
        diagnostic_source_manifest_sha256=sha(DIAG/'results/reproduction_manifest.json'),
        fixed_training_binding_sha256=summary['binding_sha256'],new_training=False,new_inference=False))
    zip_path=ROOT/'paper_iou_snapshot_20261019.zip'
    assert not zip_path.exists()
    with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for item in files:z.write(ROOT/item['path'],item['path'])
        z.write(ROOT/'archive_manifest.json','archive_manifest.json')
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        for item in files:assert hashlib.sha256(z.read(item['path'])).hexdigest()==item['sha256']
    save('archive_receipt.json',dict(created_utc=now,status='VERIFIED_CONTENT_SIGNED_PAPER_SNAPSHOT',
        zip_file=zip_path.name,zip_sha256=sha(zip_path),bytes=zip_path.stat().st_size,
        manifest_sha256=sha(ROOT/'archive_manifest.json'),payload_files=len(files)+1,
        original_diagnostic_files_verified=len(source_manifest['files']),original_final_weights_verified=9,
        embedded_original_images=39,records=234,strict_iou_thresholds=[.1,.2,.3,.4,.5,.6,.7,.75,.8,.9],
        changed_original_files=False,independent_reviewer=False,new_training=False,new_inference=False))
    replay_diag=[x for x in result['candidate_center_diagnostics'] if x['arm']=='geometry_replay']
    print('PAPER ARCHIVE VERIFIED',zip_path,'bytes',zip_path.stat().st_size,'SHA',sha(zip_path))
    print(json.dumps(replay_diag,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
