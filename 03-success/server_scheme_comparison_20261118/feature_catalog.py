import hashlib,json
from pathlib import Path
import numpy as np
from new_common import *
specs=[('all_2320_image_features.npz','1060 original frames plus 1260 patches','all_2320_feature_rows.json'),('full_image_features.npz','1060 original-frame features','all_2320_feature_rows.json'),('embedding_features.npz','1260 patch image/mixed/caption/reference vectors','dataset.json'),('instruct_features.npz','1260 patch Instruct visual-token means in five layers plus prompt-end features','dataset.json'),('search_base_features.npz','All fixed-window candidate image features; owners indexes search_manifest.json','search_manifest.json'),('search_action_features.npz','Zoom/context action image features','search_actions.json'),('relation_view_features.npz','96 cases: five image views and two relation texts','relation_feature_rows.json')]
catalog=[]
for filename,description,index in specs:
    p=OUT/filename;assert p.exists(),p
    with np.load(p,allow_pickle=False) as data:
        fields={key:{'shape':list(data[key].shape),'dtype':str(data[key].dtype)} for key in data.files}
        for key in data.files:
            if data[key].dtype.kind=='f':assert np.isfinite(data[key]).all(),(filename,key)
        if filename=='all_2320_image_features.npz':
            assert data['image'].shape==data['mixed'].shape==(2320,2048)
            assert sum(data['kind']=='full')==1060 and sum(data['kind']=='patch')==1260
            for key in ['image','mixed']:assert np.max(np.abs(np.linalg.norm(data[key],axis=1)-1))<1e-5
            rows=json.loads((OUT/index).read_text(encoding='utf-8'))['rows'];assert list(data['ids'])==[r['id'] for r in rows]
        if filename=='search_action_features.npz':assert len(data['emb'])==len(json.loads((OUT/index).read_text(encoding='utf-8'))['rows'])
    h=hashlib.sha256()
    with p.open('rb') as f:
        while b:=f.read(8*1024**2):h.update(b)
    catalog.append({'file':filename,'description':description,'fields':fields,'row_index':index,'bytes':p.stat().st_size,'sha256':h.hexdigest()})
save('feature_catalog.json',{'image_encoder':EMBED,'instruct':INSTRUCT,'notes':['All NPZ files load with allow_pickle=False','Embedding image/mixed vectors are L2-normalized float32 exported from BF16 inference','Instruct hidden features are visual-token means in layers 3,9,18,27,35, not normalized; end is the multimodal prompt-end state','bbox coordinates and source image identifiers are in the row-index JSON files'],'files':catalog})
(ROOT/'features_export.done').touch();print('FEATURE_CATALOG_VERIFIED',len(catalog),flush=True)
