"""Independent seeded shapes and source-group splits; no real image or annotation access."""
from pathlib import Path
import importlib.util
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt
from common import ROOT, Budget, write, sha, append

HELPER=ROOT.parent/'review/几何曲线合成_20261101/generate_pilot_v2.py'

def load_helper():
    spec=importlib.util.spec_from_file_location('procedural_shape_helper',HELPER)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def make_band(rng,helper):
    # Single-curvature connected distractors, no deliberate S or spiral. No crossing other cores.
    t=np.linspace(-1,1,150)
    if rng.random()<.5:
        q=np.c_[t,rng.uniform(.05,.85)*t*t]
    else:
        a=t*rng.uniform(.4,1.2)
        q=np.c_[np.cos(a),rng.uniform(.5,1.2)*np.sin(a)]
    q-=(q.max(0)+q.min(0))/2
    q*=rng.uniform(60,240)/np.ptp(q,axis=0).max()
    a=rng.uniform(-np.pi,np.pi)
    q=q@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]).T+rng.uniform(20,420,2)
    widths=rng.uniform(6,24)*(.8+.2*np.sin(np.linspace(0,np.pi,len(q))))
    return q,widths,helper.tube_mask(q,widths)

def make_target(rng,helper,family):
    local,params=helper.local_curve(family,rng,int(rng.integers(0,24)))
    local-=(local.max(0)+local.min(0))/2
    local*=rng.uniform(90,190)/np.ptp(local,axis=0).max()
    a=rng.uniform(-np.pi,np.pi)
    local=local@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]).T
    for _ in range(500):
        p=local+rng.uniform(105,335,2)
        w=rng.uniform(7,22)*(.8+.2*np.sin(np.linspace(0,np.pi,len(p))))
        body=helper.tube_mask(p,w)
        yy,xx=np.where(body>.01)
        if len(xx)>20 and np.max(np.hypot(xx-219.5,yy-219.5))<212:
            return p,w,body,params
    raise RuntimeError('bounded target placement exhausted')

def render(bg,emission,fov,noise):
    return np.clip((bg+230*(-np.expm1(-np.maximum(emission,0)/230))+noise)*fov,0,255).astype('uint8')

def prepare(run,c):
    run=Path(run)
    out=run/'dataset'
    out.mkdir(exist_ok=False)
    (out/'images').mkdir()
    (out/'masks').mkdir()
    h=load_helper()
    budget=Budget(run,c)
    rows=[]
    groups=[]
    yy,xx=np.mgrid[:440,:440]
    # Different seed namespaces make development/test independent of curriculum expansion.
    for split,total,namespace in [('train',c['train_groups'],1),('validation',c['validation_groups'],2),('test',c['test_groups'],3)]:
        for index in range(total):
            seed=c['seed']*10000000+namespace*100000+index
            rng=np.random.default_rng(seed)
            family='s_curve' if index%2==0 else 'spiral_curve'
            gid=f'{split}_{index:04d}'
            p,w,target,params=make_target(rng,h,family)
            _,target_light=h.luminosity(p,w,rng)
            box=h.continuous_bbox(target)
            mask_path=f'masks/{gid}.png'
            Image.fromarray((target*255).astype('uint8')).save(out/mask_path)
            groups.append({'group_id':gid,'split':split,'geometry_seed':seed,'family':family,
                'geometry_parameters':params,'centerline_xy':p.round(3).tolist(),
                'width_profile_pixels':w.round(3).tolist(),'bbox_xyxy':box,'mask':mask_path,
                'mask_sha256':sha(out/mask_path)})
            for difficulty in range(3):
                # New scene randomness is independent from geometry and absent/present identity.
                view_rng=np.random.default_rng(seed*10+difficulty)
                bg,fov=h.background(view_rng)
                noise=view_rng.normal(0,1.0,(440,440))
                brightness=['dim','medium','bright'][(index+difficulty)%3]
                gain=float(view_rng.uniform(*{'dim':(60,110),'medium':(140,220),'bright':(260,350)}[brightness]))
                occupied=target>.01
                surrounding_core=np.zeros_like(occupied)
                surrounding=np.zeros((440,440),dtype=np.float32)
                wanted=[2,5,9][difficulty]
                added=0
                attempts=0
                while added<wanted and attempts<1500:
                    attempts+=1
                    q,bw,alpha=make_band(view_rng,h)
                    support=(alpha>.01)&(fov>.5)
                    if support.sum()<100:
                        continue
                    distance=distance_transform_edt(~occupied)
                    if np.any(distance[support]<view_rng.uniform(3,8)):
                        continue
                    _,light=h.luminosity(q,bw,view_rng)
                    surrounding+=light*float(view_rng.uniform(80,330))
                    occupied|=support
                    surrounding_core|=support
                    added+=1
                if added!=wanted:
                    raise RuntimeError(f'bounded noncrossing band placement exhausted: {gid}/{difficulty}')
                assert not np.any(surrounding_core & (target>=.5))
                circle_params=[]
                if difficulty:
                    for _ in range(2 if difficulty==1 else 4):
                        for attempt in range(500):
                            radius=float(view_rng.uniform(9,25))
                            cx,cy=view_rng.uniform(35,405,2)
                            if np.hypot(cx-219.5,cy-219.5)+radius+5>216:
                                continue
                            if np.any((np.hypot(xx-cx,yy-cy)<radius+10)&(target>.01)):
                                continue
                            circle_params.append((cx,cy,radius,float(view_rng.uniform(220,250))))
                            break
                        else:
                            raise RuntimeError('bounded circle placement exhausted')
                for present in [False,True]:
                    pixels=render(bg,surrounding+(target_light*gain if present else 0),fov,noise)
                    pixels=pixels.astype('float32')
                    for cx,cy,radius,value in circle_params:
                        alpha=np.clip(radius+.7-np.hypot(xx-cx,yy-cy),0,1)
                        pixels=pixels*(1-alpha)+value*alpha
                    pixels=np.clip(pixels,0,255).astype('uint8')
                    rid=f'{gid}_d{difficulty}_{int(present)}'
                    rel=f'images/{rid}.png'
                    Image.fromarray(pixels).save(out/rel)
                    rows.append({'id':rid,'group_id':gid,'split':split,'family':family,
                        'difficulty':difficulty,'brightness':brightness,'image':rel,'image_sha256':sha(out/rel),
                        'boxes':[box] if present else [],'mask':mask_path if present else None,
                        'present':present,'band_count':added,'disks':circle_params,
                        'target_emission_gain':gain,'annotation_scope':'procedural designated complete shape instance'})
            if (index+1)%8==0 or index==total-1:
                budget.check()
                print(f'Data {split}: {index+1}/{total} independent geometry groups',flush=True)
    group_sets={s:{r['group_id'] for r in rows if r['split']==s} for s in ['train','validation','test']}
    assert not (group_sets['train']&group_sets['validation'] or group_sets['train']&group_sets['test'] or group_sets['validation']&group_sets['test'])
    for split in group_sets:
        assert len(group_sets[split])==c[f'{split}_groups' if split!='validation' else 'validation_groups']
    manifest={'schema':'synthetic_single_instance_v1','helper_sha256':sha(HELPER),'rows':rows,'groups':groups,
        'independent_geometry_groups':len(groups),'rendered_images':len(rows),'new_real_images':0,
        'group_disjoint_pass':True,'split_rule':'geometry seed, all difficulty/brightness and presence pairs together',
        'supervision':'full procedural geometry only; no real-aurora weak adaptation in this feasibility trial',
        'background_rule':'individually single-curvature noncrossing bands and bright disks; no intentional S or spiral distractors',
        'semantic_caveat':'procedural geometry references are complete by construction; not an exhaustive physical-aurora label definition'}
    write(out/'manifest.json',manifest)
    append(run/'journal.jsonl',{'event':'data_complete','groups':len(groups),'images':len(rows),'manifest_sha256':sha(out/'manifest.json')})
    return out/'manifest.json'
