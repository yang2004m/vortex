import collections,json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from new_common import *
torch.set_num_threads(6);rng=np.random.default_rng(42)
def iou(a,b):
    a=np.asarray(a);b=np.asarray(b);lo=np.maximum(a[...,None,:2],b[...,:2]);hi=np.minimum(a[...,None,2:],b[...,2:]);inter=np.maximum(hi-lo,0).prod(-1);aa=np.maximum(a[...,2:]-a[...,:2],0).prod(-1)[...,None];bb=np.maximum(b[...,2:]-b[...,:2],0).prod(-1);return inter/np.maximum(aa+bb-inter,1e-8)
def top(boxes,scores,k=5):
    order=np.argsort(-scores);keep=[]
    for j in order:
        if not keep or (iou(boxes[j:j+1],boxes[keep])[0]<.3).all():keep.append(j)
        if len(keep)==k:break
    return keep
def metrics(boxes,scores,gt):
    keep=top(boxes,scores);v=iou(boxes[keep],gt);best=v.max(0)
    return {'best5_iou':float(best.mean()),'recall5_05':float((best>=.5).mean()),'top1_iou':float(v[0].mean()),'keep':keep}
rows=dataset();by=collections.defaultdict(list)
for r in rows:by[r['image_key']].append(r)
audit=json.loads((AUDIT/'manifest.json').read_text(encoding='utf-8'));full={r['image_key']:r for r in audit['jobs'] if r['kind']=='full'}
manifest=OUT/'search_manifest.json'
if manifest.exists():cases=json.loads(manifest.read_text(encoding='utf-8'))
else:
    cases=[]
    for split,n in [('train',32),('val',16),('test',16)]:
        for group in ['001','002']:
            eligible=[key for key,rs in by.items() if rs[0]['split']==split and rs[0]['group']==group];rng.shuffle(eligible)
            for key in eligible[:n//2]:
                r=full[key];cases.append({'id':key,'split':split,'day':by[key][0]['day'],'asset':str(AUDIT/r['asset']),'gt':[x['bbox'] for x in by[key]]})
    save('search_manifest.json',cases)
cache=OUT/'search_base_features.npz'
if cache.exists():z=np.load(cache);emb=z['emb'];boxes=z['boxes'];owners=z['owners']
else:
    model=load_embedder();all_emb=[];all_boxes=[];owners=[]
    for n,c in enumerate(cases):
        im=image(c['asset']);w,h=im.size;grey=np.asarray(im.convert('L'));bs=[]
        for s in [64,110,176]:
            xs=sorted(set([*range(0,max(1,w-s+1),s//2),max(0,w-s)]));ys=sorted(set([*range(0,max(1,h-s+1),s//2),max(0,h-s)]))
            for y in ys:
                for x in xs:
                    b=[x,y,min(x+s,w),min(y+s,h)]
                    if (grey[b[1]:b[3],b[0]:b[2]]>1).mean()>=.05:bs.append(b)
        ims=[{'image':im.crop(tuple(b))} for b in bs];all_emb.append(encode(model,ims,64));all_boxes.extend(bs);owners.extend([n]*len(bs));im.close();print('SEARCH_BASE',n+1,len(cases),len(bs),flush=True)
    emb=np.concatenate(all_emb);boxes=np.array(all_boxes);owners=np.array(owners);np.savez_compressed(cache,emb=emb,boxes=boxes,owners=owners)
    del model;torch.cuda.empty_cache()
split=np.array([c['split'] for c in cases]);tr=np.isin(owners,np.flatnonzero(split=='train'));va=np.isin(owners,np.flatnonzero(split=='val'))
geometry=boxes/440.;quality=np.zeros(len(boxes));targetboxes=np.zeros_like(geometry)
for n,c in enumerate(cases):
    ix=np.flatnonzero(owners==n);values=iou(boxes[ix],np.array(c['gt']));quality[ix]=values.max(1);targetboxes[ix]=np.array(c['gt'])[values.argmax(1)]/440
pca=make_pipeline(StandardScaler(),PCA(n_components=32,random_state=42));pca.fit(emb[tr]);features=np.column_stack([pca.transform(emb),geometry])
models=[]
for alpha in [1,10,100]:
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha));model.fit(features[tr],quality[tr]);score=model.predict(features);vals=[]
    for n,c in enumerate(cases):
        if c['split']=='val':
            ix=np.flatnonzero(owners==n);vals.append(metrics(boxes[ix],score[ix],np.array(c['gt']))['best5_iou'])
    models.append((float(np.mean(vals)),alpha,model))
v,alpha,ranker=max(models,key=lambda t:(t[0],t[1]));scores=ranker.predict(features)
actions_cache=OUT/'search_action_features.npz';actionmeta=[]
for n,c in enumerate(cases):
    ix=np.flatnonzero(owners==n);chosen=top(boxes[ix],scores[ix],10)
    for local in chosen:
        for kind in ['zoom','context']:actionmeta.append({'case':n,'row':int(ix[local]),'kind':kind})
save('search_actions.json',{'rows':[dict(a,feature_row=i,image_id=cases[a['case']]['id'],box_xyxy=boxes[a['row']].tolist()) for i,a in enumerate(actionmeta)],'feature_file':'search_action_features.npz'})
if actions_cache.exists():actionemb=np.load(actions_cache)['emb']
else:
    model=load_embedder();model.min_pixels=256*256;actionemb=[]
    for n,c in enumerate(cases):
        im=image(c['asset']);entries=[]
        for a in [a for a in actionmeta if a['case']==n]:
            b=boxes[a['row']].astype(float)
            if a['kind']=='context':
                center=(b[:2]+b[2:])/2;half=(b[2:]-b[:2])*.75;b=np.r_[center-half,center+half];b[[0,2]]=b[[0,2]].clip(0,im.width);b[[1,3]]=b[[1,3]].clip(0,im.height)
            entries.append({'image':im.crop(tuple(np.rint(b).astype(int)))})
        actionemb.append(encode(model,entries,32));im.close();print('SEARCH_ACTION',n+1,len(cases),flush=True)
    actionemb=np.concatenate(actionemb);np.savez_compressed(actions_cache,emb=actionemb);del model;torch.cuda.empty_cache()
actionfeatures=np.column_stack([pca.transform(actionemb),np.array([geometry[a['row']] for a in actionmeta])]);newscore=ranker.predict(actionfeatures)
def simulate(n,chosen,lam=1.,refine=None):
    ix=np.flatnonzero(owners==n);s=scores[ix].copy();bs=boxes[ix].astype(float).copy();lookup={row:j for j,row in enumerate(ix)}
    for ai in chosen:
        a=actionmeta[ai];j=lookup[a['row']];s[j]=(1-lam)*s[j]+lam*newscore[ai]
        if refine is not None:
            value=np.clip((geometry[a['row']]+refine.predict(actionfeatures[ai:ai+1])[0])*440,0,440)
            lo=np.minimum(value[:2],value[2:]).clip(0,439);hi=np.maximum(value[:2],value[2:]).clip(1,440)
            bs[j]=np.r_[lo,np.maximum(hi,lo+1)]
    return metrics(bs,s,np.array(cases[n]['gt']))|{'top_boxes':bs[top(bs,s)].tolist(),'selected_actions':[actionmeta[a] for a in chosen]}
fixed={n:[i for i,a in enumerate(actionmeta) if a['case']==n and a['kind']=='zoom'][:2] for n in range(len(cases))}
cal=[]
for lam in [0,.25,.5,1]:cal.append((np.mean([simulate(n,fixed[n],lam)['best5_iou'] for n,c in enumerate(cases) if c['split']=='val']),lam))
_,lam=max(cal,key=lambda x:(x[0],-x[1]));actionx=[];gain=[];atr=[];ava=[]
for ai,a in enumerate(actionmeta):
    n=a['case'];base=simulate(n,[])['best5_iou'];gain.append(simulate(n,[ai],lam)['best5_iou']-base);actionx.append(np.r_[features[a['row']],scores[a['row']],a['kind']=='context']);atr.append(cases[n]['split']=='train');ava.append(cases[n]['split']=='val')
actionx=np.array(actionx);gain=np.array(gain);selector=make_pipeline(StandardScaler(),Ridge(alpha=10));selector.fit(actionx[np.array(atr)],gain[np.array(atr)]);predgain=selector.predict(actionx)
refiner=make_pipeline(StandardScaler(),Ridge(alpha=100));arows=np.array([a['row'] for a in actionmeta]);refiner.fit(actionfeatures[np.array(atr)],(targetboxes[arows]-geometry[arows])[np.array(atr)])
rng=np.random.default_rng(4242);records=[]
for n,c in enumerate(cases):
    ais=[i for i,a in enumerate(actionmeta) if a['case']==n];randoms=rng.choice([i for i in ais if actionmeta[i]['kind']=='zoom'],2,replace=False).tolist();learned=[];used=set()
    for ai in sorted(ais,key=lambda i:-predgain[i]):
        if predgain[ai]<=0:break
        if actionmeta[ai]['row'] in used:continue
        learned.append(ai);used.add(actionmeta[ai]['row'])
        if len(learned)==2:break
    oracle=sorted(ais,key=lambda i:-gain[i])[:2]
    conditions={'baseline':simulate(n,[]),'fixed_top2':simulate(n,fixed[n],lam),'random2':simulate(n,randoms,lam),'learned_budget2':simulate(n,learned,lam),'learned_plus_refinement':simulate(n,learned,lam,refiner),'oracle_action_diagnostic':simulate(n,oracle,lam)}
    ix=np.flatnonzero(owners==n);cover=iou(boxes[ix],np.array(c['gt'])).max(0)
    records.append(dict(c,conditions=conditions,pool_oracle_mean_iou=float(cover.mean()),pool_recall_05=float((cover>=.5).mean())))
summary={}
for name in records[0]['conditions']:
    test=[r for r in records if r['split']=='test'];summary[name]={k:float(np.mean([r['conditions'][name][k] for r in test])) for k in ['best5_iou','recall5_05','top1_iou']};summary[name]['mean_extra_views']=float(np.mean([len(r['conditions'][name]['selected_actions']) for r in test]))
save('probe4_results.json',{'n_images':len(cases),'n_candidates':len(boxes),'ranker_alpha_selected_on_validation':alpha,'zoom_fusion_selected_on_validation':lam,'test_summary':summary,'records':records,'limitations':['JSON proposal-box localization consistency, not expert vortex AP','Pilot uses image re-encoding and a lightweight selector, not full Instruct-caption action backend','Oracle action is a diagnostic only; test boxes never enter learned policy','Refinement is trained only on training-date JSON proposals','At most two action calls; different context sizes are logged but not claimed token-budget matched']})
print(json.dumps(summary),flush=True)
