"""Version 2: a deformed emission sheet, sampled by backward characteristics."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from flow_geometry import sample_parameters, advect, velocity, arclength_resample

def parameters(seed,index):
    p=sample_parameters(seed,index)
    p['version']='material_emission_sheet_v2'
    p['rk4_steps']=64
    # Open, asymmetric folds rather than a tightly wound isolated coil.
    strengths=[3.35,-4.1,3.6,4.25,3.3]
    p['vortices'][0]['omega']=strengths[index%5]
    if index%5==3:
        p['vortices'][0]['sigma']=[.78,.23]
        p['vortices'][0]['asymmetry']=.60
    p['initial_bow']*=1.7
    p['rotation']=[-.58,-1.0,.23,-.42,-1.13][index%5]
    p['width_unit']=[.20,.24,.19,.24,.24][index%5]
    p['viewport_center']=[205,221] if index%2==0 else [227,212]
    return p

def base_y(x,p):
    return p['initial_offset']+p['initial_slope']*x+p['initial_bow']*x*x

def geometry(p,size):
    x=np.linspace(*p['initial_x_range'],1000)
    initial=np.c_[x,base_y(x,p)]
    q=advect(initial,p)
    center=(q.max(0)+q.min(0))/2
    a=p['rotation']; rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    centered=(q-center)@rot.T
    scale=195/np.linalg.norm(centered,axis=1).max()*size/440
    viewport=np.array(p['viewport_center'])*size/440
    pixel=centered*scale+viewport
    pixel,u=arclength_resample(pixel,np.linspace(0,1,len(q)))
    return {'centerline':pixel,'material_u':u,'flow_center':center,'rotation':rot,
            'scale':scale,'viewport':viewport}

def inverse_map(g,p,size):
    yy,xx=np.mgrid[:size,:size]
    q=(np.stack([xx,yy],axis=-1)-g['viewport'])@g['rotation']/g['scale']+g['flow_center']
    dt=-1/p['rk4_steps']
    for step in range(p['rk4_steps']):
        t=1+step*dt
        k1=velocity(q,t,p); k2=velocity(q+.5*dt*k1,t+.5*dt,p)
        k3=velocity(q+.5*dt*k2,t+.5*dt,p); k4=velocity(q+dt*k3,t+dt,p)
        q+=dt*(k1+2*k2+2*k3+k4)/6
    return q

def consistency(g,p):
    x=np.linspace(-1.4,1.4,11); initial=np.c_[x,base_y(x,p)]
    q=advect(initial,p); dt=-1/p['rk4_steps']
    for step in range(p['rk4_steps']):
        t=1+step*dt
        k1=velocity(q,t,p); k2=velocity(q+.5*dt*k1,t+.5*dt,p)
        k3=velocity(q+.5*dt*k2,t+.5*dt,p); k4=velocity(q+dt*k3,t+dt,p)
        q+=dt*(k1+2*k2+2*k3+k4)/6
    return float(np.max(np.linalg.norm(q-initial,axis=1)))
