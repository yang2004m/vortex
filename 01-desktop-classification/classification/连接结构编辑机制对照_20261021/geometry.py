import hashlib
import json
import math
from pathlib import Path
import numpy as np

SPLITS={'train':384,'dev':96,'test_iid':128,'test_order':128,'test_angle':128,'test_gap':128,'test_clutter':128}
NODE_D=12
EDGE_D=6
PATH_D=70
N=24
ARMS=('A_bag','B_gnn','C_path','D_local_edit','E_global_edit','F_wrong_edit')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def dump(path,value):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


def intrinsic(sign,angle,radius=.1):
    t=np.linspace(0,angle,33)
    xy=np.column_stack((radius*np.sin(t),sign*radius*(1-np.cos(t))))
    tangent=np.array([np.cos(angle),sign*np.sin(angle)])
    return xy,tangent


def chain(order,angle,center,rotation):
    # Primitive IDs0..3 bend positive and4..7 negative; only their placement/order changes.
    curves=[None]*8; pose=np.array([0.,0.]); heading=rotation
    for index in order:
        sign=1 if index<4 else -1
        curve,endpoint_tangent=intrinsic(sign,angle)
        rot=np.array([[np.cos(heading),-np.sin(heading)],[np.sin(heading),np.cos(heading)]])
        world=curve@rot.T+pose
        curves[index]=dict(points=world,ts=np.array([np.cos(heading),np.sin(heading)]),
                           te=np.array([np.cos(heading+sign*angle),np.sin(heading+sign*angle)]),
                           k=sign*10.,length=.1*angle)
        pose=world[-1];heading+=sign*angle
    cloud=np.concatenate([c['points'] for c in curves])
    shift=np.asarray(center)-(cloud.max(axis=0)+cloud.min(axis=0))/2
    for c in curves:c['points']=c['points']+shift
    return curves


def make_neighbors(nodes):
    count=len(nodes)
    starts,ends=nodes[:,:2],nodes[:,2:4]
    gap=np.linalg.norm(ends[:,None,:]-starts[None,:,:],axis=-1)
    align=nodes[:,6:8]@nodes[:,4:6].T
    neighbors=np.zeros((count,2),np.int64);mask=np.zeros((count,2),np.float32)
    edge=np.zeros((count,2,EDGE_D),np.float32)
    for i in range(count):
        candidate=[j for j in range(count) if i//2!=j//2 and gap[i,j]<=.22 and align[i,j]>-.25]
        candidate.sort(key=lambda j:(float(gap[i,j]/.1+1-align[i,j]),j))
        for k,j in enumerate(candidate[:2]):
            neighbors[i,k]=j;mask[i,k]=1
            ti,tj=nodes[i,6:8],nodes[j,4:6]
            edge[i,k]=[gap[i,j]/.1,align[i,j],ti[0]*tj[1]-ti[1]*tj[0],
                       nodes[i,8]*nodes[j,8],
                       np.linalg.norm((starts[i]+ends[i]-starts[j]-ends[j])/2)/.2,
                       min(nodes[i,10],nodes[j,10])]
    return neighbors,mask,edge


def paths_flat(nodes,neighbors,mask,edges):
    output=np.zeros((48,4,PATH_D),np.float32)
    for root in range(48):
        beam=[([root],[],0.)]
        for depth in range(3):
            expanded=[]
            for path,used_edges,cost in beam:
                last=path[-1]
                valid=[k for k in range(2) if mask[last,k] and int(neighbors[last,k])//2 not in {n//2 for n in path}]
                if not valid:
                    expanded.append((path,used_edges,cost))
                for k in valid:
                    nxt=int(neighbors[last,k]); ef=edges[last,k]
                    expanded.append((path+[nxt],used_edges+[ef],cost+float(ef[0]+1-ef[1])))
            # Prefer full observed paths, then geometric compatibility. No label/instance input.
            expanded.sort(key=lambda p:(-len(p[0]),p[2],p[0]))
            beam=expanded[:4]
        while len(beam)<4:beam.append(beam[-1])
        for k,(path,ef,cost) in enumerate(beam):
            block=np.zeros((4,NODE_D),np.float32);valid=np.zeros(4,np.float32);eb=np.zeros((3,EDGE_D),np.float32)
            block[:len(path)]=nodes[path];valid[:len(path)]=1
            if ef:eb[:len(ef)]=ef
            output[root,k]=np.r_[block.reshape(-1),valid,eb.reshape(-1)]
    return output


def group(split,index):
    split_i=list(SPLITS).index(split)
    rng=np.random.default_rng(np.random.SeedSequence([2026,split_i,index,745]))
    angle=float(rng.uniform(55,70) if split=='test_angle' else rng.uniform(30,50))*np.pi/180
    positive=[0,1,2,3,4,5,6,7]
    negatives=([0,4,1,5,2,6,3,7],[0,1,4,5,2,3,6,7])
    if split=='test_order':
        positive=[0,1,2,4,5,6,3,7]
        negatives=([0,1,4,2,5,6,3,7],)
    negative=list(negatives[int(rng.integers(len(negatives)))])
    context_positive=bool(rng.integers(2))
    context_order=positive if context_positive else negative
    direction=float(rng.uniform(-np.pi,np.pi))
    # The edited structure appears on either side; the second structure is unchanged across the pair.
    side=int(rng.choice([-1,1]));centers=[np.array([side*.4,0.])+rng.normal(0,.07,2),np.array([-side*.4,0.])+rng.normal(0,.07,2)]
    base=chain(positive,angle,centers[0],direction)
    edited=chain(negative,angle,centers[0],direction)
    context=chain(context_order,angle,centers[1],float(rng.uniform(-np.pi,np.pi)))
    clutter=[]
    for j in range(8):
        sign=1 if j<4 else -1
        points,_=intrinsic(sign,angle)
        theta=float(rng.uniform(-np.pi,np.pi)); rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        if split=='test_clutter':
            sample=context[int(rng.integers(8))]['points'][int(rng.choice([0,32]))]
            center=sample+rng.normal(0,.025,2)
        else:center=rng.uniform([-.7,-.5],[.7,.5])
        clutter.append(dict(points=points@rot.T+center,ts=np.array([np.cos(theta),np.sin(theta)]),
                            te=np.array([np.cos(theta+sign*angle),np.sin(theta+sign*angle)]),k=sign*10.,length=.1*angle))
    confidence=rng.uniform(.55,1.,N)
    k_noise=rng.normal(1,.03,N);len_noise=rng.normal(1,.02,N)
    sigma=.025 if split=='test_gap' else .005
    endpoints_noise=rng.normal(0,sigma,(N,2,2))
    tangent_noise=rng.normal(0,.03,(N,2))
    perm=rng.permutation(N)
    affected=(np.arange(N)<8)[perm]
    wrong=np.zeros(N,bool);wrong[np.flatnonzero(~affected)[:8]]=True
    arrays={k:[] for k in ('nodes','neighbors','edge_mask','edges','path_flat','labels','observed_boxes','true_boxes','true_box_mask')}
    for version,main in enumerate((base,edited)):
        curves=main+context+clutter
        nodes=[];obs_boxes=[]
        for original_i in perm:
            c=curves[int(original_i)]
            start,end=c['points'][0]+endpoints_noise[original_i,0],c['points'][-1]+endpoints_noise[original_i,1]
            ta=np.arctan2(c['ts'][1],c['ts'][0])+tangent_noise[original_i,0]
            tb=np.arctan2(c['te'][1],c['te'][0])+tangent_noise[original_i,1]
            ts,te=np.array([np.cos(ta),np.sin(ta)]),np.array([np.cos(tb),np.sin(tb)])
            curvature=c['k']*k_noise[original_i]*.1
            arc_length=c['length']*len_noise[original_i]/.1
            q=float(confidence[original_i])
            nodes.append(np.r_[start,end,ts,te,curvature,arc_length,q,1.])
            nodes.append(np.r_[end,start,-te,-ts,-curvature,arc_length,q,1.])
            # Observable support, not true object box: approximate noisy observed arc extent.
            observed=c['points']+np.linspace(endpoints_noise[original_i,0],endpoints_noise[original_i,1],33)
            obs_boxes.append(np.r_[observed.min(axis=0),observed.max(axis=0)])
        nodes=np.asarray(nodes,np.float32)
        neighbors,mask,edges=make_neighbors(nodes)
        labels=np.r_[np.full(8,version==0),np.full(8,context_positive),np.zeros(8,dtype=bool)][perm].astype(np.float32)
        true_boxes=np.zeros((2,4),np.float32);true_box_mask=np.zeros(2,bool)
        for instance,target in enumerate((version==0,context_positive)):
            if target:
                cloud=np.concatenate([c['points'] for c in (main if instance==0 else context)])
                true_boxes[instance]=np.r_[cloud.min(axis=0),cloud.max(axis=0)];true_box_mask[instance]=True
        for key,value in dict(nodes=nodes,neighbors=neighbors,edge_mask=mask,edges=edges,
                              path_flat=paths_flat(nodes,neighbors,mask,edges),labels=labels,
                              observed_boxes=np.asarray(obs_boxes,np.float32),true_boxes=true_boxes,true_box_mask=true_box_mask).items():
            arrays[key].append(value)
    result={k:np.stack(v) for k,v in arrays.items()}
    result['affected']=affected.astype(np.float32);result['wrong']=wrong.astype(np.float32)
    # Exact local intrinsic bag match; position/orientation/order are not claimed matched.
    if not np.array_equal(result['nodes'][0,:,8:12],result['nodes'][1,:,8:12]):
        raise AssertionError('Paired local curvature/length/confidence changed')
    unchanged=np.repeat(~affected,2)
    if not np.array_equal(result['nodes'][0,unchanged],result['nodes'][1,unchanged]):
        raise AssertionError('Unedited observation changed')
    if np.sum(affected*wrong)!=0 or affected.sum()!=8:
        raise AssertionError('Affected/diagnostic masks invalid')
    info=dict(group_id=f'{split}_{index:04d}',split=split,index=index,angle=float(angle),
              positive_order=positive,negative_order=negative,context_positive=context_positive,
              primitive_permutation=perm.tolist(),endpoint_noise_std=sigma,
              graph_labels=[True,context_positive],local_intrinsic_bag_equal=True,unedited_observations_equal=True)
    return result,info
