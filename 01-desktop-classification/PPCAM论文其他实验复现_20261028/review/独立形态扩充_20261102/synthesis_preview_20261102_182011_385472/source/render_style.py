import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from scipy.spatial import cKDTree
def draw_band(q,u,rng,width,peak,asym=.6,width_knots=None,light_knots=None):
    values=gaussian_filter1d(rng.uniform(.35,1.5,28),1)
    strength=np.interp(u,np.linspace(0,1,len(values)),values)
    w=width*(.7+.4*np.sin(5*u+rng.uniform(0,6))+.3*np.exp(-((u-.68)/.16)**2))
    if width_knots is not None:
        w=np.interp(u,np.linspace(0,1,len(width_knots)),width_knots)
        w*=1+.08*np.sin(13*u)
    if light_knots is not None:
        strength*=np.interp(u,np.linspace(0,1,len(light_knots)),light_knots)
    strength*=.18+.82*np.sin(np.pi*u)**.25
    # Separate the sharp limb from a much wider displaced translucent curtain.
    # Nearest material ridge sampling avoids fold-caustic spikes from summing
    # large Gaussian normal stamps in areas where normal directions converge.
    yy,xx=np.mgrid[:440,:440];pixels=np.c_[xx.ravel(),yy.ravel()]
    distance,idx=cKDTree(q).query(pixels)
    tang=np.gradient(q,axis=0);tang/=np.maximum(np.linalg.norm(tang,axis=1,keepdims=True),1e-8)
    no=np.c_[-tang[:,1],tang[:,0]]
    sign=np.sign(np.sum((pixels-q[idx])*no[idx],axis=1))
    dn=distance*sign;sig=np.maximum(1,w[idx]/2.7)
    cross=.55*np.exp(-.5*(dn/sig)**2)+.45*np.exp(-.5*((dn-asym*sig)/(.64*sig))**2)
    core=(peak*strength[idx]*cross).reshape(440,440).astype('float32')
    broad=gaussian_filter(core,float(np.mean(w)*.62))*.37
    return core,broad,w,strength
