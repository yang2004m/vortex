import json,time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score,roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from new_common import *
rows=dataset();ins=np.load(OUT/'instruct_features.npz');emb=np.load(OUT/'embedding_features.npz');ids=np.array([r['id'] for r in rows]);assert np.array_equal(ids,ins['ids']) and np.array_equal(ids,emb['ids'])
tr=np.array([r['split']=='train' for r in rows]);va=np.array([r['split']=='val' for r in rows]);te=np.array([r['split']=='test' for r in rows]);y=np.array([r['relation_proxy'] for r in rows])
photo=[]
for r in rows:
    im=image(r['asset']);a=np.asarray(im.convert('L'),dtype=float)/255;w,h=im.size;photo.append([a.mean(),a.std(),*np.quantile(a,[.1,.5,.9]),np.log1p(w),np.log1p(h),w/h]);im.close()
def project(x,n=16):
    p=make_pipeline(StandardScaler(),PCA(n_components=min(n,x.shape[1],int(tr.sum())-1),random_state=42));p.fit(x[tr]);return p.transform(x)
features={'photometric_geometry':np.array(photo),'embedding_image16':project(emb['image']),'embedding_mixed16':project(emb['mixed']),'embedding_mixed32_capacity_control':project(emb['mixed'],32),'generated_caption16':project(emb['caption']),'instruct_prompt_end16':project(ins['end'])}
for layer in ins['layers']:
    z=project(ins[f'layer_{layer}']);features[f'instruct_visual_layer{layer}_16']=z;features[f'mixed_plus_layer{layer}_16']=np.column_stack([features['embedding_mixed16'],z])
results=[]
for name,x in features.items():
    candidates=[]
    for c in [.01,.1,1]:
        model=make_pipeline(StandardScaler(),LogisticRegression(C=c,max_iter=2000,class_weight='balanced',random_state=42));model.fit(x[tr],y[tr]);score=balanced_accuracy_score(y[va],model.predict(x[va]));candidates.append((score,c,model))
    score,c,model=max(candidates,key=lambda z:(z[0],-z[1]));pred=model.predict_proba(x[te])[:,1]
    results.append({'variant':name,'val_balanced_accuracy':float(score),'test_balanced_accuracy':float(balanced_accuracy_score(y[te],pred>=.5)),'test_auc':float(roc_auc_score(y[te],pred)),'selected_C':c,'readout_dimensions':x.shape[1]})
    save('probe5_readouts.json',{'task':'Date-held-out prediction of JSON-description return/fold keywords, not vortex detection','n_train':int(tr.sum()),'n_val':int(va.sum()),'n_test':int(te.sum()),'positive_fraction':{s:float(y[m].mean()) for s,m in [('train',tr),('val',va),('test',te)]},'results':results})
best=max([r for r in results if r['variant'].startswith('mixed_plus_')],key=lambda r:r['val_balanced_accuracy'])
save('probe5_summary.json',{'selected_by_validation':best,'embedding_mixed16':next(r for r in results if r['variant']=='embedding_mixed16'),'equal_capacity_control':next(r for r in results if r['variant']=='embedding_mixed32_capacity_control'),'limitations':['Proxy labels extracted from unverified reference wording','No end-to-end LoRA; this is the frozen-feature gate required before LoRA','No claim that a hidden dimension is a named causal concept','No vortex AP or expert contour accuracy measured']})
print(json.dumps(best),flush=True)
