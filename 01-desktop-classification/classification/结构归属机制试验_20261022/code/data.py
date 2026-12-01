"""Stateless visible-geometry routing probe; hidden provenance is never a feature."""
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
PERMS = list(itertools.permutations(range(3)))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def signature(perms):
    return '-'.join(''.join(map(str, p)) for p in perms)


def geometry(seed, sections, protocol):
    rng = np.random.default_rng(seed)
    t = np.linspace(0., 1., protocol['data']['dense_samples'])
    xs = np.linspace(.07, .93, sections)
    ys = np.linspace(.18, .82, 3)
    endpoints = {}
    main = []
    for col, x in enumerate(xs):
        for lane, y in enumerate(ys):
            y0, y1 = y + rng.uniform(-.022, .022, 2)
            bend = rng.uniform(-.035, .035)
            pts = np.stack([x - .027 + .054*t, y0 + (y1-y0)*t + bend*np.sin(np.pi*t)**2], 1)
            endpoints[(col, lane)] = (pts[0], pts[-1])
            main.append(dict(points=pts, main_id=col*3+lane,
                             width=float(rng.uniform(.014,.035)), bright=float(rng.uniform(.45,.95))))
    return main, endpoints


def make_view(perms, main, endpoints, anchor, marked_end):
    selected = []
    lane = anchor
    for col in range(len(perms)+1):
        selected.append(lane)
        if col < len(perms):
            lane = int(perms[col][lane])
    nodes = []
    for original in main:
        node = dict(original)
        col,lane = divmod(node['main_id'],3)
        node.update(target=float(lane == selected[col]),
                    anchor=float(col == 0 and lane == anchor),
                    marked=float(col == len(perms) and lane == marked_end))
        nodes.append(node)
    t = np.linspace(0.,1.,len(main[0]['points']))[:,None]
    for col,p in enumerate(perms):
        for lane in range(3):
            start = endpoints[(col,lane)][1]
            end = endpoints[(col+1,int(p[lane]))][0]
            dx = (end[0]-start[0])*.38
            c1 = start + [dx,0.]
            c2 = end - [dx,0.]
            pts = (1-t)**3*start + 3*(1-t)**2*t*c1 + 3*(1-t)*t*t*c2 + t**3*end
            nodes.append(dict(points=pts,main_id=-1,target=float(lane==selected[col]),
                              anchor=0.,marked=0.,width=.024,bright=.7))
    return nodes, float(selected[-1] == marked_end)


def tensorize(nodes, rng_seed, protocol, pieces=1, appearance=False):
    rng = np.random.default_rng(rng_seed)
    all_nodes = []
    for node in nodes:
        total = len(node['points'])-1
        for part in range(pieces):
            p = dict(node)
            lo,hi = part*total//pieces,(part+1)*total//pieces
            p['points'] = node['points'][lo:hi+1]
            p['anchor'] = node['anchor'] if part==0 else 0.
            p['marked'] = node['marked'] if part==pieces-1 else 0.
            all_nodes.append(p)
    rng.shuffle(all_nodes)
    nmax = protocol['data']['max_nodes']
    assert len(all_nodes)<=nmax
    out = dict(x=np.zeros((nmax,25),np.float32), valid=np.zeros(nmax,bool),
               target=np.zeros(nmax,np.float32),weight=np.zeros(nmax,np.float32),
               main_id=np.full(nmax,-1,np.int64))
    for i,node in enumerate(all_nodes):
        pts = node['points']
        q = np.linspace(0,len(pts)-1,8)
        sample = np.stack([np.interp(q,np.arange(len(pts)),pts[:,d]) for d in range(2)],1)
        tangent = np.concatenate([pts[1]-pts[0],pts[-1]-pts[-2]]).reshape(2,2)
        tangent /= np.linalg.norm(tangent,axis=1,keepdims=True)
        length = np.linalg.norm(np.diff(pts,axis=0),axis=1).sum()
        width,bright = node['width'],node['bright']
        if appearance:
            width *= 1.8
            bright *= .22
        feat = np.r_[(sample*2-1).reshape(-1),tangent.reshape(-1),length,width,bright,node['anchor'],node['marked']]
        assert feat.shape==(25,) and np.isfinite(feat).all()
        out['x'][i]=feat;out['valid'][i]=True;out['target'][i]=node['target']
        out['weight'][i]=length;out['main_id'][i]=node['main_id']
    assert out['x'][:,23].sum()==1 and out['x'][:,24].sum()==1
    return out


def generate_family(seed, sections, protocol):
    rng = np.random.default_rng(seed)
    perms = np.array([PERMS[int(rng.integers(6))] for _ in range(sections-1)],int)
    anchor = int(rng.integers(3))
    selected=[anchor]
    for p in perms:
        selected.append(int(p[selected[-1]]))
    k = int(rng.integers(1,sections-2))
    old_lane=selected[k+1]
    other=int(rng.choice([i for i in range(3) if i!=old_lane]))
    swap=np.arange(3);swap[old_lane],swap[other]=other,old_lane
    edited=perms.copy()
    edited[k]=swap[perms[k]]
    edited[k+1]=perms[k+1][swap]
    label=int(seed%2)
    marked=selected[-1] if label else int(rng.choice([i for i in range(3) if i!=selected[-1]]))
    main,endpoints=geometry(seed+100000000,sections,protocol)
    views=[]
    for p in (perms,edited):
        nodes,cls=make_view(p,main,endpoints,anchor,marked)
        assert cls==label
        views.append(nodes)
    # Same complete mapping, changed observable connection, changed main ownership.
    for start in range(3):
        aa=bb=start
        for p,q in zip(perms,edited):aa=int(p[aa]);bb=int(q[bb])
        assert aa==bb
    return views, dict(seed=int(seed),sections=sections,anchor=anchor,marked=marked,
                       cls=label,edit_stage=k,signature_a=signature(perms),signature_b=signature(edited))


def stack_families(records,protocol,pieces=1,appearance=False):
    out={k:[] for k in ('x','valid','target','weight','main_id')};classes=[]
    for record in records:
        views,meta=generate_family(record['seed'],record['sections'],protocol)
        encoded=[tensorize(v,record['seed']+j*100003,protocol,pieces,appearance) for j,v in enumerate(views)]
        for key in out:out[key].append(np.stack([v[key] for v in encoded]))
        classes.append([meta['cls']]*2)
    result={k:np.stack(v) for k,v in out.items()}
    result['cls']=np.array(classes,np.float32)
    return result


def endpoint_trace(features, valid):
    """Observable nearest-endpoint traversal; no provenance or labels consumed."""
    f=features[valid];n=len(f);points=f[:,:16].reshape(n,8,2)
    start=points[:,0];end=points[:,-1]
    idx=np.flatnonzero(f[:,23]>.5)
    assert len(idx)==1
    selected=np.zeros(n,bool);i=int(idx[0])
    for _ in range(n):
        assert not selected[i]
        selected[i]=True
        dist=np.linalg.norm(start-end[i],axis=1)
        nearest=float(dist[~selected].min()) if (~selected).any() else float('inf')
        if nearest>2e-6:break
        candidates=np.flatnonzero((dist<=nearest+1e-8)&(~selected))
        if len(candidates)>1:
            # A split may fall at a crossing. Match the observed directed tangent,
            # never the private source identity. Exact ties remain an error.
            similarity=f[candidates,16:18]@f[i,18:20]
            order=np.argsort(similarity)
            assert similarity[order[-1]]-similarity[order[-2]]>1e-6,'Ambiguous directed continuation'
            i=int(candidates[order[-1]])
        else:
            i=int(candidates[0])
    padded=np.zeros(len(valid),bool);padded[valid]=selected
    return padded


def prepare(protocol):
    data_dir=ROOT/'data';data_dir.mkdir(parents=True,exist_ok=True)
    assert not (data_dir/'manifest.json').exists(),'Data already prepared; do not overwrite'
    cfg=protocol['data'];seen=set();records={};counter=cfg['seed']
    for name,count,sections in [('train',cfg['train_families'],cfg['sections']),
                                ('val',cfg['val_families'],cfg['sections']),
                                ('test',cfg['test_families'],cfg['sections']),
                                ('test_long',cfg['long_families'],cfg['long_sections'])]:
        rr=[]
        while len(rr)<count:
            seed=counter;counter+=1
            _,meta=generate_family(seed,sections,protocol)
            keys={(sections,meta['signature_a']),(sections,meta['signature_b'])}
            if keys&seen:continue
            # Balance accepted families exactly, rather than conditioning on topology.
            if meta['cls']!=len(rr)%2:continue
            seen.update(keys);rr.append(meta)
        records[name]=rr
    payload={};files={}
    for name in ['train','val','test','test_long','test_split','test_appearance']:
        rr=records['test'] if name in ('test_split','test_appearance') else records[name]
        tensors=stack_families(rr,protocol,pieces=2 if name=='test_split' else 1,
                               appearance=name=='test_appearance')
        for fam in range(len(rr)):
            for view in (0,1):
                traced=endpoint_trace(tensors['x'][fam,view],tensors['valid'][fam,view])
                assert np.array_equal(traced[tensors['valid'][fam,view]],
                                      tensors['target'][fam,view][tensors['valid'][fam,view]]>.5)
        p=data_dir/(name+'.npz');np.savez_compressed(p,**tensors)
        files[str(p.relative_to(ROOT))]=sha(p)
        payload[name]={'families':len(rr),'views':len(rr)*2,
                       'positive_views':int(tensors['cls'].sum()),
                       'valid_nodes':int(tensors['valid'].sum()),
                       'oracle_trace_correct':True}
    record_path=data_dir/'family_records.json'
    record_path.write_text(json.dumps(records,indent=2),encoding='utf-8')
    files[str(record_path.relative_to(ROOT))]=sha(record_path)
    manifest={'schema':1,'files':files,'splits':payload,'scope':protocol['scope']}
    (data_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(payload,indent=2))


def build_dataset(protocol):
    manifest=json.loads((ROOT/'data'/'manifest.json').read_text(encoding='utf-8'))
    result={}
    for name in manifest['splits']:
        p=ROOT/'data'/(name+'.npz')
        assert sha(p)==manifest['files'][str(p.relative_to(ROOT))]
        with np.load(p,allow_pickle=False) as z:
            result[name]={k:torch.from_numpy(z[k].copy()) for k in z.files}
    return result


if __name__=='__main__':
    prepare(json.loads((ROOT/'protocol.json').read_text(encoding='utf-8')))
