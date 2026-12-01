import json
import numpy as np
import torch
from new_common import *
torch.set_num_threads(8)
audit=json.loads((AUDIT/'results.json').read_text(encoding='utf-8'));all_rows=audit['rows'];full=[r for r in all_rows if r['kind']=='full'];patch=np.load(OUT/'embedding_features.npz');patch_lookup={str(k):i for i,k in enumerate(patch['ids'])}
cache=OUT/'full_image_features.npz'
if cache.exists():data=np.load(cache);full_image=data['image'];full_mixed=data['mixed']
else:
    model=load_embedder()
    full_image=encode(model,[{'image':str(AUDIT/r['asset'])} for r in full],16);print('FULL_IMAGE',len(full),flush=True)
    full_mixed=encode(model,[{'image':str(AUDIT/r['asset']),'text':r['generated_text']} for r in full],16);print('FULL_MIXED',len(full),flush=True)
    np.savez_compressed(cache,ids=np.array([r['id'] for r in full]),image=full_image,mixed=full_mixed)
full_lookup={r['id']:i for i,r in enumerate(full)};image_vectors=[];mixed_vectors=[];index=[]
for n,r in enumerate(all_rows):
    if r['kind']=='full':i=full_lookup[r['id']];image_vectors.append(full_image[i]);mixed_vectors.append(full_mixed[i])
    else:i=patch_lookup[r['id']];image_vectors.append(patch['image'][i]);mixed_vectors.append(patch['mixed'][i])
    index.append({'row':n,'id':r['id'],'kind':r['kind'],'image_key':r['image_key'],'asset':r['asset'],'source_image':r['source_image'],'source_json':r['source_json'],'bbox_xyxy_pixels':r.get('bbox_xyxy_pixels'),'caption':r['generated_text']})
np.savez_compressed(OUT/'all_2320_image_features.npz',ids=np.array([r['id'] for r in all_rows]),kind=np.array([r['kind'] for r in all_rows]),image=np.array(image_vectors),mixed=np.array(mixed_vectors))
save('all_2320_feature_rows.json',{'model':EMBED,'dtype':'float32 exported from BF16 inference, L2-normalized','instruction':"Represent the user's input.",'image_features':'image only','mixed_features':'image plus its generated Instruct caption','shape':[len(all_rows),2048],'rows':index})
print('EXPORTED_2320_IMAGE_FEATURES',flush=True)
