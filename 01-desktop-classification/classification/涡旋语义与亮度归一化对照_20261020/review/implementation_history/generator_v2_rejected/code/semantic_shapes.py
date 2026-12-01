"""Known procedural category targets, not natural aurora or physical-vorticity labels."""
import math,hashlib,json
import cv2
import numpy as np
import torch
from photometry import field

VERSION='vortex-category-histogram-pair-v2'
SIZE=224
POS_FAMILIES=('arch_spiral','log_spiral','elliptic_spiral')
NEG_FAMILIES=('c_arc','s_curve','wavy','straight','bright_blob','closed_ring')
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def object_sha(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def local_rng(seed,step,split):
    key=f'{VERSION}/{split}/{seed}/{step}'.encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8],'little'))

def paths(rng,pos_family,neg_family):
    n=480;t=np.linspace(0.,1.,n)
    turns=float(rng.uniform(.8,1.55));theta=2*math.pi*turns*t
    radius=.2+.8*t if pos_family!='log_spiral' else np.exp(np.log(.2)*(1-t))
    positive=np.c_[radius*np.cos(theta),radius*np.sin(theta)]
    if pos_family=='elliptic_spiral':positive[:,1]*=float(rng.uniform(.55,.8))
    if neg_family=='c_arc':
        angle=np.linspace(-float(rng.uniform(.65,.95))*math.pi/2,float(rng.uniform(.65,.95))*math.pi/2,n)
        negative=np.c_[np.cos(angle),np.sin(angle)]
    elif neg_family=='s_curve':negative=np.c_[2*t-1,.65*np.sin(2*math.pi*(t-.5))]
    elif neg_family=='wavy':negative=np.c_[2*t-1,.25*np.sin(3*math.pi*t)]
    elif neg_family=='straight':negative=np.c_[2*t-1,(2*t-1)*.025]
    elif neg_family=='closed_ring':negative=np.c_[np.cos(2*math.pi*t),np.sin(2*math.pi*t)]
    elif neg_family=='bright_blob':negative=np.zeros((n,2))
    else:raise ValueError(neg_family)
    angle=float(rng.uniform(-math.pi,math.pi));flip=int(rng.choice([-1,1]))
    rot=np.array([[math.cos(angle),-math.sin(angle)],[math.sin(angle),math.cos(angle)]])
    center=np.array([rng.uniform(99,125),rng.uniform(99,125)])
    extent=float(rng.uniform(66,105))
    pp=[]
    for points in (positive,negative):
        q=points.copy();q[:,0]*=flip;q=q@rot.T
        if np.max(np.ptp(q,axis=0))>1e-8:
            q=(q-(q.max(0)+q.min(0))/2)*(extent/np.max(np.ptp(q,axis=0)))
        pp.append(q+center)
    box=np.r_[pp[0].min(0)-7,pp[0].max(0)+7].clip(0,SIZE-1).tolist()
    return pp,box,dict(turns=turns,rotation=angle,reflection=flip,center=center.tolist(),extent=extent,
                       procedural_positive_radius_monotone=True)

def rank_equalize(a,b,mask):
    """Give both category images exactly the same histogram within the fixed FOV."""
    av=a[mask];bv=b[mask]
    common=((np.sort(av.astype(np.float64))+np.sort(bv.astype(np.float64)))/2).astype(np.float32)
    out=[]
    for source,values in ((a,av),(b,bv)):
        order=np.argsort(values,kind='stable');mapped=np.empty_like(values);mapped[order]=common
        x=source.copy();x[mask]=mapped;out.append(x)
    assert np.array_equal(np.sort(out[0][mask]),np.sort(out[1][mask]))
    return out

def make_group(seed,step,split='train'):
    rng=local_rng(seed,step,split);mask=field(SIZE)
    pos=POS_FAMILIES[(step-1)%len(POS_FAMILIES)];neg=NEG_FAMILIES[(step-1)%len(NEG_FAMILIES)]
    curves,box,geometry=paths(rng,pos,neg)
    yy,xx=np.mgrid[:SIZE,:SIZE];frames=[];views=[];rendered=[]
    for view in range(2):
        # Nuisance draws are shared between categories and independent of the label.
        dim=view==0
        level=float(rng.uniform(.03,.11) if dim else rng.uniform(.12,.3))
        amplitude=float(rng.uniform(.13,.27) if dim else rng.uniform(.38,.62))
        width=int(rng.integers(2,6));blur=float(rng.uniform(.6,1.4))
        noise_std=float(rng.uniform(.004,.015))
        bx,by=rng.uniform(-.025,.025,2)
        background=level+bx*(xx-SIZE/2)/SIZE+by*(yy-SIZE/2)/SIZE+rng.normal(0,noise_std,(SIZE,SIZE))
        category_images=[];masks=[]
        for j,curve in enumerate(curves):
            stroke=np.zeros((SIZE,SIZE),np.float32)
            if j==1 and neg=='bright_blob':
                c=geometry['center'];s=float(width*1.6)
                stroke=np.exp(-((xx-c[0])**2+(yy-c[1])**2)/(2*s*s)).astype(np.float32)
            else:cv2.polylines(stroke,[np.rint(curve).astype(np.int32)],False,1.,width,cv2.LINE_AA)
            stroke=cv2.GaussianBlur(stroke,(0,0),blur)
            image=np.clip(background+amplitude*stroke,0,1).astype(np.float32)
            image[~mask]=np.clip(level*.3,0,1)
            category_images.append(image);masks.append(stroke)
        pair=rank_equalize(*category_images,mask)
        frames.extend(pair);rendered.extend(masks)
        views.append(dict(view='dim' if dim else 'bright',background=level,amplitude=amplitude,width=width,
                          blur=blur,noise_std=noise_std,gradient=[float(bx),float(by)],
                          matched_pixel_histogram_sha256=array_sha(np.sort(pair[0][mask]))))
    # [positive dim, negative dim, positive bright, negative bright]
    a=np.stack(frames);images=np.repeat(a[:,None],3,axis=1).copy()
    assert np.isfinite(images).all() and images.min()>=0 and images.max()<=1
    boxes=[box,[],box,[]]
    boxes=[[b] if b else [] for b in boxes]
    metadata=dict(version=VERSION,seed=seed,step=step,split=split,order=['positive_dim','negative_dim','positive_bright','negative_bright'],
        positive_family=pos,negative_family=neg,geometry=geometry,views=views,
        semantic_scope='Procedural spiral/ordinary-curve distinction only; neither necessary nor sufficient definition of natural auroral vortex.',
        histogram_scope='Exact matched intensity histogram within circle; original rendering nuisances shared, final backgrounds need not remain pixelwise identical after rank mapping.')
    return dict(image=torch.from_numpy(images),boxes=boxes,metadata=metadata,image_sha256=array_sha(images),
                target_sha256=object_sha(boxes),metadata_sha256=object_sha(metadata),rendered=np.stack(rendered))

def detection_batch(group):
    return dict(image=group['image'],boxes=group['boxes'])
