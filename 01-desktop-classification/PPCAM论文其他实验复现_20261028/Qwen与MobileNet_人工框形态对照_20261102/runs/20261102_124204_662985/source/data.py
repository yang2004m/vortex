"""Bounded human-reference-derived synthetic dataset, strict parent split, CPU only."""
from pathlib import Path
import sys,json,copy,hashlib,os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter
from PIL import Image
from common import ROOT,Budget,write,read,sha,append
HELPER=ROOT/'generator/boxed_morphology_preview.py'
sys.path.insert(0,str(ROOT/'generator'))
from boxed_morphology_preview import PROTOTYPES,make_image,smooth_curve,draw_band

PARENTS={'train':[1,6,19],'validation':[3],'test':[7]}

def synthesize(task):
    run,split,index,seed,reference,prototype=task
    run=Path(run);out=run/'dataset';rng=np.random.default_rng(seed)
    original=np.array(prototype['points'],dtype=float)
    box=np.array(reference['xyxy'],dtype=float);center=(box[:2]+box[2:])/2
    # All backgrounds/lighting/presence variants of one geometry stay together.
    render_rng=np.random.default_rng(seed+400000)
    extra_angle=float(render_rng.uniform(-.075,.075));extra_scale=float(render_rng.uniform(.90,1.08));extra_offset=render_rng.uniform(-9,9,2)
    extra_rot=np.array([[np.cos(extra_angle),-np.sin(extra_angle)],[np.sin(extra_angle),np.cos(extra_angle)]])
    for attempt in range(24):
        angle=float(rng.uniform(-np.pi,np.pi));scale=float(rng.uniform(.70,1.18))
        rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
        newcenter=rng.uniform(128,312,2)
        corners=np.array([[box[0],box[1]],[box[0],box[3]],[box[2],box[1]],[box[2],box[3]]])
        corners=(corners-center)@rot.T*scale+newcenter
        candidate=np.r_[corners.min(0),corners.max(0)]
        cc=(candidate[:2]+candidate[2:])/2
        bc=np.array([[candidate[0],candidate[1]],[candidate[0],candidate[3]],[candidate[2],candidate[1]],[candidate[2],candidate[3]]])
        transformed=(bc-cc)@extra_rot.T*extra_scale+cc+extra_offset
        low=transformed.min(0)-3;high=transformed.max(0)+3
        final_corners=np.array([[low[0],low[1]],[low[0],high[1]],[high[0],low[1]],[high[0],high[1]]])
        if np.max(np.linalg.norm(final_corners-219.5,axis=1))<210:break
    else:raise RuntimeError('bounded target placement failed')
    prototype=copy.deepcopy(prototype);reference=copy.deepcopy(reference)
    prototype['points']=((original-center)@rot.T*scale+newcenter).tolist()
    reference['xyxy']=np.r_[corners.min(0),corners.max(0)].tolist()
    image,wholemask,q,params,draft,layers=make_image(prototype,reference,seed+400000,return_layers=True)
    # The designated target is a local geometric fold, not the entire long ribbon.
    assert np.max(np.linalg.norm(np.array([[draft[0],draft[1]],[draft[2],draft[3]]])-219.5,axis=1))<213
    yy,xx=np.mgrid[:440,:440]
    # Replace the local folding path by a smooth single-direction bridge for paired negatives.
    inside=(q[:,0]>=draft[0])&(q[:,0]<=draft[2])&(q[:,1]>=draft[1])&(q[:,1]<=draft[3])
    indices=np.flatnonzero(inside);assert len(indices)>4
    first=max(0,int(indices[0])-25);last=min(len(q)-1,int(indices[-1])+25)
    negative_q=q.copy();t=np.linspace(0,1,last-first+1)
    negative_q[first:last+1]=(1-t[:,None])*q[first]+t[:,None]*q[last]
    width=np.array(params['core_width_pixels']);strength=np.array(params['ridge_strength_profile'])
    # Spatial replacement is confined to the designated neighborhood, retaining the scene.
    from scipy.spatial import cKDTree
    distance,near=cKDTree(negative_q).query(np.c_[xx.ravel(),yy.ravel()])
    sig=np.maximum(1,width[near]/2.7)
    bridge=(prototype['peak']*strength[near]*np.exp(-.5*(distance/sig)**2)).reshape(440,440)
    bridge+=.37*gaussian_filter(bridge,float(np.mean(width)*.62))
    gate=((xx>=draft[0]-8)&(xx<=draft[2]+8)&(yy>=draft[1]-8)&(yy<=draft[3]+8)).astype(float)
    gate=gaussian_filter(gate,5)
    absent=np.maximum(0,layers['emission']-gate*layers['principal']+gate*bridge)
    gid=f'{split}_{index:04d}';maskrel=f'masks/{gid}.png'
    # Mask explicitly covers only the designated synthetic local region of the main band.
    localmask=np.uint8((wholemask>0)&(xx>=draft[0])&(xx<=draft[2])&(yy>=draft[1])&(yy<=draft[3]))*255
    Image.fromarray(localmask).save(out/maskrel)
    u=np.linspace(0,1,len(q));np.savez_compressed(out/'geometry'/f'{gid}.npz',centerline=q,negative_centerline=negative_q,core_width=width)
    rows=[]
    # Difficulty changes acquisition blur/background haze and target contrast, not labels.
    for difficulty in range(3):
        vrng=np.random.default_rng(seed*10+difficulty)
        brightness=['dim','medium','bright'][(index+difficulty)%3]
        gain=float(vrng.uniform(*{'dim':(.48,.72),'medium':(.85,1.15),'bright':(1.35,1.8)}[brightness]))
        noise=vrng.normal(0,[.7,1.2,1.7][difficulty],(440,440))
        haze=gaussian_filter(vrng.normal(size=(440,440)),20);haze/=max(haze.std(),1e-8)
        bg=np.clip(layers['background']+[0,2,5][difficulty]+haze*[1,2,4][difficulty],1,58)
        for present,emission in [(False,absent),(True,layers['emission'])]:
            e=gaussian_filter(emission,[.25,.65,1.15][difficulty])*gain
            pixels=bg+(255-bg)*(1-np.exp(-e/130))+noise
            pixels=np.uint8(np.clip(pixels*layers['fov'],0,255))
            rid=f'{gid}_d{difficulty}_{int(present)}';rel=f'images/{rid}.png'
            Image.fromarray(pixels).save(out/rel)
            rows.append({'id':rid,'group_id':gid,'split':split,'family':'local_open_fold','profile':prototype['name'],
                'difficulty':difficulty,'brightness':brightness,'image':rel,'image_sha256':sha(out/rel),
                'boxes':[draft.tolist()] if present else [],'mask':maskrel if present else None,'present':present,
                'parent_group_id':reference['image_id'],'reference_index':prototype['index'],
                'annotation_scope':'designated local synthetic fold envelope; not physical aurora truth','generation_seed':seed})
    group={'group_id':gid,'split':split,'geometry_seed':seed,'parent_group_id':reference['image_id'],
        'reference_index':prototype['index'],'family':'local_open_fold','bbox_xyxy':draft.tolist(),
        'placement_sampling_attempts':attempt+1,'rotation':angle,'scale':scale,'center':newcenter.tolist(),
        'reference_sha256':reference['source_sha256'],'mask':maskrel,'mask_sha256':sha(out/maskrel),
        'geometry':f'geometry/{gid}.npz','new_independent_real_observation':False}
    write(out/'geometry'/f'{gid}.json',group)
    return rows,group

def prepare(run,c):
    run=Path(run);out=run/'dataset';out.mkdir(exist_ok=False)
    for name in ['images','masks','geometry']:(out/name).mkdir()
    refs=read(ROOT/'generator/reference_boxes.json')
    tasks=[];parent_records=[]
    for split in ['train','validation','test']:
        for index in range(c[split+'_groups']):
            parent=PARENTS[split][index%len(PARENTS[split])]
            proto=next(p for p in PROTOTYPES if p['index']==parent)
            ref=next(r for r in refs if r['index']==parent and r['box_index']==0)
            if ref['image_id'] not in {r['image_id'] for r in parent_records}:parent_records.append(ref)
            seed=c['seed']*10000000+['train','validation','test'].index(split)*100000+index
            tasks.append((str(run),split,index,seed,ref,proto))
    # CPU workers have no model imports; only image synthesis is parallelized.
    rows=[];groups=[];budget=Budget(run,c)
    with ProcessPoolExecutor(max_workers=c.get('cpu_generation_workers',4)) as pool:
        for n,(batch,g) in enumerate(pool.map(synthesize,tasks,chunksize=1),1):
            rows.extend(batch);groups.append(g)
            if n%8==0 or n==len(tasks):
                budget.check();append(run/'journal.jsonl',{'event':'data_progress','groups':n,'images':len(rows),'total_groups':len(tasks)})
                print(f'Synthesis {n}/{len(tasks)} groups; {len(rows)}/{len(tasks)*6} images',flush=True)
    parentsets={s:{g['parent_group_id'] for g in groups if g['split']==s} for s in PARENTS}
    assert all(not parentsets[a]&parentsets[b] for a,b in [('train','validation'),('train','test'),('validation','test')])
    assert len({r['id'] for r in rows})==len(rows)==6*sum(c[s+'_groups'] for s in PARENTS)
    manifest={'schema':'human_reference_derived_local_fold_v1','rows':rows,'groups':groups,'rendered_images':len(rows),
        'independent_geometry_groups':len(groups),'independent_real_reference_parents':5,'parent_source_records':parent_records,
        'reference_parent_split':{s:sorted(v) for s,v in parentsets.items()},'group_disjoint_pass':True,'parent_disjoint_pass':True,
        'split_rule':'reference parent first: train indices1/6/19, validation3, test7; all descendants stay with parent',
        'supervision':'procedurally designated local fold envelopes, candidate synthetic supervision; not human-confirmed new real labels',
        'negative_rule':'same scene with local fold replaced by a smooth bridge, no designated target; accidental semantics not independently verified',
        'new_real_images':0,'design_exposed_holdout':True,'helper_sha256':sha(HELPER),
        'semantic_caveat':'only 5 real design parents; geometric variants are not independent real events, no claim of real localization F1'}
    write(out/'manifest.json',manifest)
    append(run/'journal.jsonl',{'event':'data_complete','groups':len(groups),'images':len(rows),'manifest_sha256':sha(out/'manifest.json')})
    return out/'manifest.json'
