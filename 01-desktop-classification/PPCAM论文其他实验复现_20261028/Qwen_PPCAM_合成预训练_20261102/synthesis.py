"""CPU flow-advection scenes, geometric labels, paired non-occluding lighting interventions."""
from pathlib import Path
import copy,math,time,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from scipy.spatial import cKDTree
from PIL import Image,ImageDraw,ImageFont
from common import ROOT,PROJECT,read,write,sha,append,budget
from vendor.flow_geometry import sample_parameters,advect,normal,arclength_resample
from vendor.render_style import draw_band
YY,XX=np.mgrid[:440,:440];PIX=np.c_[XX.ravel(),YY.ravel()];RAD=np.hypot(XX-219.5,YY-219.5);FOV=np.clip((219.5-RAD)/1.5,0,1)

def geometry(family,seed):
    rng=np.random.default_rng(seed);p=sample_parameters(26000000+family*997,family%5)
    # Family parameters are frozen before split; descendants vary rigid pose/acquisition.
    p['rk4_steps']=64
    u=np.linspace(0,1,420);x=np.linspace(*p['initial_x_range'],len(u))
    initial=np.c_[x,p['initial_offset']+p['initial_slope']*x+p['initial_bow']*x*x]
    widths=p['width_unit']*(.9+.2*np.sin(5*u+p['width_phase'])+.35*np.exp(-((u-.63)/.16)**2))
    no=normal(initial);material=advect(np.stack([initial,initial-no*widths[:,None]/2,initial+no*widths[:,None]/2]),p)
    q=material[0];s=np.r_[0,np.linalg.norm(np.diff(q,axis=0),axis=1).cumsum()]
    ang=np.unwrap(np.arctan2(np.gradient(q[:,1]),np.gradient(q[:,0])))
    turn=np.abs(np.gradient(gaussian_filter1d(ang,3)))
    turn[:65]=0;turn[-65:]=0;mid=int(np.argmax(gaussian_filter1d(turn,15)))
    lo=max(0,mid-85);hi=min(len(q),mid+86);center=q[lo:hi].mean(0)
    a=float(rng.uniform(-np.pi,np.pi));rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    extent=np.ptp(q[lo:hi],axis=0).max();scale=float(rng.uniform(85,150))/max(extent,1e-5)
    transformed=(material-center)@rot.T*scale
    # Place the local structure throughout valid FOV, independent of illumination class.
    offset=rng.uniform(125,315,2)
    transformed+=offset;w=np.linalg.norm(transformed[2]-transformed[1],axis=1)
    w=gaussian_filter1d(w,5).clip(6,28)
    q=transformed[0];q,w=arclength_resample(q,w,count=460)
    # The source local material interval is retained through arc-length resampling.
    original_arc=np.r_[0,np.linalg.norm(np.diff(transformed[0],axis=0),axis=1).cumsum()]
    arc=np.linspace(0,original_arc[-1],460)
    local_sel=(arc>=original_arc[lo])&(arc<=original_arc[hi-1]);local=q[local_sel];localw=w[local_sel]
    d,near=cKDTree(local).query(PIX);mask=(d.reshape(440,440)<=localw[near].reshape(440,440)/2)&(RAD<213)
    ys,xs=np.where(mask)
    if len(xs)<80 or len(local)<20:raise RuntimeError('Empty/invalid procedural support')
    bbox=[float(xs.min()),float(ys.min()),float(xs.max()+1),float(ys.max()+1)]
    if min(bbox)<12 or max(bbox)>428:raise RuntimeError('Target clipped; source seed retained, no retry')
    return q,w,local,mask,bbox,p

def scene(task):
    out,split,index,family,seed=task;out=Path(out);rng=np.random.default_rng(seed)
    q,w,local,mask,bbox,p=geometry(family,seed)
    u=np.linspace(0,1,len(q));wk=np.interp(np.linspace(0,1,24),u,w).tolist()
    lk=gaussian_filter1d(rng.uniform(.4,1.5,14),1).tolist()
    core,broad,_,_=draw_band(q,u,rng,1,175,width_knots=wk,light_knots=lk)
    texture=gaussian_filter(rng.normal(size=(440,440)),(2.5,7));texture/=max(texture.std(),1e-6)
    principal=core*np.clip(1+.13*texture,.5,1.6)+broad
    # One-sided material curtain, not uniform-width luminous line.
    from scipy.ndimage import shift
    principal+=.05*shift(gaussian_filter(core,3),(5,9),order=1,mode='constant')
    distance,_=cKDTree(local).query(PIX);protection=np.clip(distance.reshape(440,440)/40,0,1)**2
    neighbors=np.zeros((440,440),np.float32)
    for j in range(6):
        t=np.linspace(-1,1,150);angle=rng.uniform(-np.pi,np.pi);v=np.array([np.cos(angle),np.sin(angle)]);n=np.array([-v[1],v[0]])
        ctr=rng.uniform(35,405,2);line=ctr+t[:,None]*v*rng.uniform(70,180)+(rng.uniform(-1,1)*t*t)[:,None]*n*35
        c,b,_,_=draw_band(line,np.linspace(0,1,len(t)),rng,1,float(rng.uniform(30,110)),width_knots=rng.uniform(8,30,7),light_knots=rng.uniform(.1,1.4,7))
        neighbors+=(c+b)*protection
    disks=[];disk=np.zeros_like(neighbors)
    for j in range(3):
        # Fixed, bounded rejection samples recorded; never cover the target neighborhood.
        for attempt in range(100):
            xy=rng.uniform(30,410,2);r=float(rng.uniform(3,9))
            if np.linalg.norm(xy-219.5)<195 and np.min(np.linalg.norm(local-xy,axis=1))>40+r:break
        else:raise RuntimeError('Disk placement exhausted')
        rr=np.hypot(XX-xy[0],YY-xy[1]);disk+=(rr<r)*rng.uniform(150,550)+35*np.exp(-.5*(rr/(2*r))**2)
        disks.append([*xy.tolist(),r])
    low=gaussian_filter(rng.normal(size=(440,440)),22);low/=max(low.std(),1e-6)
    bg=np.clip(rng.uniform(6,15)+3*low+5*(YY/440)**2,2,32)
    category=index%4;present=category!=3
    # Negatives contain a smooth non-folding band through the same neighborhood.
    if not present:
        t=np.linspace(-1,1,260);ctr=local.mean(0);angle=rng.uniform(-np.pi,np.pi);v=np.array([np.cos(angle),np.sin(angle)]);n=np.array([-v[1],v[0]])
        nq=ctr+t[:,None]*v*170+(t*t)[:,None]*n*rng.uniform(-25,25)
        c,b,_,_=draw_band(nq,np.linspace(0,1,260),rng,1,175,width_knots=rng.uniform(7,25,10),light_knots=lk)
        principal=c+b
    gains=[(1.1,.55),(.7,.9),(.40,1.6),(rng.uniform(.4,1.2),1.3)][category]
    gid=f'{split}_{index:05d}';rows=[]
    Image.fromarray(np.uint8(mask if present else np.zeros_like(mask))*255).save(out/'masks'/f'{gid}.png')
    # Swap brightness emphasis without changing shape, target identity, or target support.
    for view,(tg,bg_gain) in enumerate([gains,(gains[0]*rng.uniform(.8,1.3),gains[1]*rng.uniform(.35,.7))]):
        emission=principal*tg+neighbors*bg_gain+disk*(.6 if view else 1)
        pixels=bg+(255-bg)*(-np.expm1(-np.maximum(emission,0)/130))
        pixels+=rng.normal(0,.8,(440,440));pixels=np.uint8(np.clip(pixels*FOV,0,255))
        rid=f'{gid}_v{view}';path=out/'images'/f'{rid}.png';Image.fromarray(pixels).save(path)
        rows.append({'id':rid,'scene_id':gid,'family_id':f'flow_{family:03d}','split':split,'view':view,'present':present,
            'image':str(path),'image_sha256':sha(path),'mask':str(out/'masks'/f'{gid}.png'),
            'boxes':[bbox] if present else [],'scenario':['bright','matched','dim_with_bright_clutter','negative'][category],
            'seed':seed,'target_gain':float(tg),'background_gain':float(bg_gain),'annotation':'procedural local material support, not physical truth'})
    np.savez_compressed(out/'geometry'/f'{gid}.npz',centerline=q,local_centerline=local,width=w)
    write(out/'geometry'/f'{gid}.json',{'family_id':family,'flow':p,'seed':seed,'bbox':bbox,'disks':disks,'present':present,'new_human_labels':0})
    return rows

def prepare(out,preview=False):
    out=Path(out);c=read(ROOT/'config.json')
    for d in ['images','masks','geometry']:(out/d).mkdir(parents=True,exist_ok=False)
    tasks=[];offset=0
    counts={'train':64} if preview else c['synthetic_scenes']
    for si,(split,count) in enumerate(counts.items()):
        nf=c['family_counts'][split]
        for i in range(count):tasks.append((str(out),split,i,offset+i%nf,260000000+si*100000+i*103))
        offset+=nf
    rows=[];started=time.time()
    with ProcessPoolExecutor(max_workers=c['cpu_workers']) as pool:
        for i,batch in enumerate(pool.map(scene,tasks,chunksize=1),1):
            rows.extend(batch)
            if i%16==0:
                if time.time()-started>2400:raise RuntimeError('CPU synthesis40min budget')
                budget(out);print(f'SYNTH {i}/{len(tasks)} scenes',flush=True)
    sets={s:{r['family_id'] for r in rows if r['split']==s} for s in counts}
    assert all(not sets[a]&sets[b] for a in sets for b in sets if a!=b)
    for r in rows:r['mask_sha256']=sha(r['mask'])
    manifest={'rows':rows,'scenes':len(tasks),'images':len(rows),'split_families':{s:sorted(v) for s,v in sets.items()},
        'family_disjoint':True,'new_real_observations':0,'real_pixels_composited':False,
        'source_policy':'new flow parameter families; prior prompt/style only; no new human heldout traces',
        'heldout_meaning':'procedural family holdout, not independent physical events','generator_sha256':sha(__file__)}
    write(out/'manifest.json',manifest)
    chosen=[r for r in rows if r['view']==0][:64];sheet=Image.new('RGB',(8*220,8*250),(20,25,30));draw=ImageDraw.Draw(sheet)
    for i,r in enumerate(chosen):
        im=Image.open(r['image']).convert('RGB');d=ImageDraw.Draw(im)
        for b in r['boxes']:d.rectangle(b,outline='orange',width=2)
        x=i%8*220;y=i//8*250;sheet.paste(im.resize((220,220)),(x,y));draw.text((x+5,y+223),f'{i:02d} {r["scenario"]}',fill='white')
    sheet.save(out/'preview64.png');return manifest

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--preview',action='store_true');a=p.parse_args();prepare(a.out,a.preview)
