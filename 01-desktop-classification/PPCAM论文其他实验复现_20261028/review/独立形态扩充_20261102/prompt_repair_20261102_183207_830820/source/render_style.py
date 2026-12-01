import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
def normal(q):
    t=np.gradient(q,axis=0);t/=np.maximum(np.linalg.norm(t,axis=1,keepdims=True),1e-9);return np.c_[-t[:,1],t[:,0]]
def splat_curve(q,widths,intensity,size,asymmetry=None):
    field=np.zeros((size,size),dtype=np.float32)
    no=normal(q)
    tangent=np.c_[no[:,1],-no[:,0]]
    ds=np.gradient(np.r_[0.,np.linalg.norm(np.diff(q,axis=0),axis=1).cumsum()])
    for i,((cx,cy),w,b) in enumerate(zip(q,widths,intensity)):
        sigma=max(.8,w/2.7)
        st=1.6
        radius=int(np.ceil(3.2*sigma+3))
        x0,x1=max(0,int(cx)-radius),min(size,int(cx)+radius+1)
        y0,y1=max(0,int(cy)-radius),min(size,int(cy)+radius+1)
        if x0>=x1 or y0>=y1: continue
        yy,xx=np.mgrid[y0:y1,x0:x1]
        dx,dy=xx-cx,yy-cy
        t=dx*tangent[i,0]+dy*tangent[i,1]
        n=dx*no[i,0]+dy*no[i,1]
        shift=0 if asymmetry is None else asymmetry[i]*sigma
        cross=.55*np.exp(-.5*(n/sigma)**2)+.45*np.exp(-.5*((n-shift)/(.56*sigma))**2)
        field[y0:y1,x0:x1]+=b*ds[i]/(np.sqrt(2*np.pi)*st)*np.exp(-.5*(t/st)**2)*cross
    return field

def draw_band(q,u,rng,width,peak,asym=.6,width_knots=None,light_knots=None):
    w=np.interp(u,np.linspace(0,1,len(width_knots)),width_knots) if width_knots is not None else np.full(len(u),width)
    strength=np.interp(u,np.linspace(0,1,len(light_knots)),light_knots) if light_knots is not None else np.ones(len(u))
    knots=gaussian_filter1d(rng.uniform(.65,1.2,20),1)
    strength*=np.interp(u,np.linspace(0,1,len(knots)),knots)
    strength*=.15+.85*np.sin(np.pi*u)**.4
    asymmetry=asym*(.6+.25*np.sin(5*u+rng.uniform(0,6.28)))
    core=splat_curve(q,w,peak*strength,440,asymmetry)
    broad=.24*gaussian_filter(core,float(np.mean(w)*.52))
    return core,broad,w,strength
