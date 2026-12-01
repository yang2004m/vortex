import hashlib,json,tarfile,time
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent;D=R/'remote_results'
meta=json.loads((R/'delta_archive_verification.json').read_text());assert hashlib.sha256((R/'feature_additions.tar.gz').read_bytes()).hexdigest()==meta['archive_sha256']
with tarfile.open(R/'feature_additions.tar.gz') as tar:tar.extractall(D,filter='data')
manifest=json.loads((D/'final_result_manifest.json').read_text(encoding='utf-8'));total=0
for row in manifest['files']:
    p=(D/row['path']).resolve();assert p.is_relative_to(D.resolve()) and p.is_file(),row['path'];assert p.stat().st_size==row['bytes'];h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    assert h.hexdigest()==row['sha256'],row['path'];total+=row['bytes']
catalog=json.loads((D/'new_probes/feature_catalog.json').read_text(encoding='utf-8'));lines=['# 图像特征本地索引','','全部文件已下载，并与远程SHA256逐文件核对。主文件包含1060张原图和1260个patch，共2320项。','','| 特征文件 | 内容 | 数组维度 | 行索引 |','|---|---|---|---|']
for entry in catalog['files']:
    p=D/'new_probes'/entry['file'];index=D/'new_probes'/entry['row_index'];entry['local_path']=str(p.resolve());entry['local_row_index']=str(index.resolve())
    with np.load(p,allow_pickle=False) as f:
        for key,info in entry['fields'].items():assert list(f[key].shape)==info['shape'] and str(f[key].dtype)==info['dtype']
    dims='；'.join(k+': '+str(v['shape']) for k,v in entry['fields'].items() if v['dtype'].startswith('float'))
    lines.append(f'| [{entry["file"]}]({p.resolve().as_posix()}) | {entry["description"]} | {dims} | [{index.name}]({index.resolve().as_posix()}) |')
lines.extend(['','主文件字段：`ids` 为样本ID，`kind` 区分 `full` 与 `patch`；`image` 为仅图像向量，`mixed` 为图像与其Instruct描述联合编码的向量。两种向量均为2048维、float32并经过L2归一化。','','`instruct_features.npz` 保存1260个patch的8B视觉Token均值：第3、9、18、27、35层，各4096维；`end` 为多模态提示末端状态。这些隐藏特征未作L2归一化。','','读取示例：','','```python','import numpy as np',f'features = np.load(r"{D.resolve()}\\new_probes\\all_2320_image_features.npz", allow_pickle=False)','print(features["image"].shape)  # (2320, 2048)','print(features["ids"][0], features["kind"][0])','image_vectors = features["image"]','mixed_vectors = features["mixed"]','```',''])
(R/'feature_catalog.md').write_text('\n'.join(lines),encoding='utf-8');(R/'feature_catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2),encoding='utf-8')
result={'verified_files':len(manifest['files']),'verified_bytes':total,'all_files_match':True,'feature_files_verified':len(catalog['files']),'image_feature_rows':2320,'image_feature_dimensions':2048,'instruct_patch_rows':1260,'verified_epoch':time.time(),'base_archive_sha256':json.loads((R/'archive_verification.json').read_text())['archive_sha256'],'feature_archive_sha256':meta['archive_sha256']}
(R/'local_verification_final.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result),flush=True)
