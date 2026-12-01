"""Smooth material-ribbon advection. A visual geometry surrogate, not an auroral MHD solver."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter1d

PROFILES=[
    {'name':'A_单侧拉伸卷曲','vortices':[(.40,.18,.60,.29,5.5)],'shear':.62,'strain':.22,'angle':-.55,'width':.15},
    {'name':'B_回钩与延伸','vortices':[(-.20,-.13,.37,.55,-5.1)],'shear':-.56,'strain':.24,'angle':.95,'width':.13},
    {'name':'C_非对称多重折返','vortices':[(-.52,.09,.46,.30,4.8),(.64,-.13,.29,.47,-4.4)],'shear':.36,'strain':.16,'angle':.20,'width':.14},
    {'name':'D_膨胀弥散卷带','vortices':[(.20,.10,.65,.35,5.4)],'shear':.72,'strain':.25,'angle':-.38,'width':.225},
    {'name':'E_主亮带与细丝','vortices':[(-.12,.12,.36,.58,5.8),(.85,-.04,.35,.25,2.1)],'shear':-.36,'strain':.18,'angle':-1.05,'width':.16}
]

def sample_parameters(seed,index):
    rng=np.random.default_rng(seed)
    profile=PROFILES[index%len(PROFILES)]
    vortices=[]
    for x,y,sx,sy,omega in profile['vortices']:
        vortices.append({'center':[x+float(rng.uniform(-.045,.045)),y+float(rng.uniform(-.025,.025))],
            'sigma':[sx*float(rng.uniform(.92,1.08)),sy*float(rng.uniform(.92,1.08))],
            'omega':omega*float(rng.uniform(.94,1.06)),
            'drift':[float(rng.uniform(-.25,.25)),float(rng.uniform(-.15,.15))],
            'asymmetry':float(rng.uniform(.25,.55))})
    return {'seed':seed,'profile':profile['name'],'vortices':vortices,
        'shear':profile['shear'],'strain':profile['strain'],
        'initial_slope':float(rng.uniform(-.10,.10)), 'initial_bow':float(rng.uniform(.015,.065)),
        'initial_offset':float(rng.uniform(-.045,.045)),
        'initial_x_range':[-1.7-float(rng.uniform(0,.15)),1.55+float(rng.uniform(0,.15))],
        'width_unit':profile['width'],'rotation':profile['angle']+float(rng.uniform(-.2,.2)),
        'width_phase':float(rng.uniform(0,6.28)),
        'smooth_modes':[{'kx':float(rng.uniform(.8,2.2)),'ky':float(rng.uniform(.8,2.2)),
            'amplitude':float(rng.uniform(.025,.065)),'phase':float(rng.uniform(0,6.28))} for _ in range(4)],
        'quadratic_shear':float(rng.uniform(-.20,.20)),
        'viewport_center':[220+float(rng.uniform(-10,10)),220+float(rng.uniform(-10,10))],
        'rk4_steps':128,'integration_time':1.,'filament_material_offsets':[-.44,-.28,-.13,.07,.25,.41]}

def velocity(q,t,p):
    x,y=q[...,0],q[...,1]
    vx=p['shear']*y+p['strain']*x+p['quadratic_shear']*y*y
    vy=-p['strain']*y
    for v in p['vortices']:
        cx,cy=np.array(v['center'])+np.array(v['drift'])*t
        sx,sy=v['sigma']
        dx,dy=x-cx,y-cy
        # Hamiltonian local Gaussian streamfunction: divergence-free elliptic rotation.
        envelope=np.exp(-.5*((dx/sx)**2+(dy/sy)**2))
        strength=v['omega']*(.88+.12*np.cos(np.pi*t))*envelope
        asymmetry=1+v['asymmetry']*np.tanh(dx/sx)
        derivative=v['asymmetry']*(1-np.tanh(dx/sx)**2)/sx
        vx=vx-strength*(sx/sy)*dy*asymmetry
        vy=vy+strength*(sy/sx)*dx*asymmetry-strength*sx*sy*derivative
    for mode in p['smooth_modes']:
        kx,ky,a,phase=mode['kx'],mode['ky'],mode['amplitude'],mode['phase']
        vx+=a*ky*np.sin(kx*x+phase)*np.cos(ky*y-phase)
        vy-=a*kx*np.cos(kx*x+phase)*np.sin(ky*y-phase)
    return np.stack([vx,vy],axis=-1)

def advect(q,p):
    q=q.copy()
    dt=p['integration_time']/p['rk4_steps']
    for step in range(p['rk4_steps']):
        t=step*dt
        k1=velocity(q,t,p)
        k2=velocity(q+.5*dt*k1,t+.5*dt,p)
        k3=velocity(q+.5*dt*k2,t+.5*dt,p)
        k4=velocity(q+dt*k3,t+dt,p)
        q+=dt*(k1+2*k2+2*k3+k4)/6
    return q

def normal(q):
    tangent=np.gradient(q,axis=0)
    tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-9)
    return np.c_[-tangent[:,1],tangent[:,0]]

def arclength_resample(q,values=None,count=850):
    s=np.r_[0.,np.linalg.norm(np.diff(q,axis=0),axis=1).cumsum()]
    keep=np.r_[True,np.diff(s)>1e-9]
    s,q=s[keep],q[keep]
    u=np.linspace(0,s[-1],count)
    result=np.stack([np.interp(u,s,q[:,i]) for i in range(2)],axis=1)
    result_values=None if values is None else np.interp(u,s,np.asarray(values)[keep])
    return result,result_values

def build_geometry(p,size=440):
    u=np.linspace(0,1,1000)
    x=np.linspace(*p['initial_x_range'],len(u))
    y=p['initial_offset']+p['initial_slope']*x+p['initial_bow']*x*x
    initial=np.c_[x,y]
    width=p['width_unit']*(.84+.23*np.sin(5*u+p['width_phase'])+
        .45*np.exp(-((u-.63)/.14)**2))
    normals=normal(initial)
    offsets=[0.,-.5,.5]+p['filament_material_offsets']
    material=np.stack([initial+normals*width[:,None]*offset for offset in offsets])
    deformed=advect(material,p)
    q=deformed[0]
    center=(q.max(0)+q.min(0))/2
    angle=p['rotation']
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    deformed=(deformed-center)@rot.T
    # Complete ribbon lies inside the image/camera field, not a cropped ornamental curve.
    radius=np.linalg.norm(deformed.reshape(-1,2),axis=1).max()
    scale=179/radius
    deformed=deformed*scale+np.array(p['viewport_center'])
    deformed=(deformed-220)*(size/440)+size/2
    q=deformed[0]
    physical_width=np.linalg.norm(deformed[2]-deformed[1],axis=1)
    physical_width=gaussian_filter1d(physical_width,5)
    # Cap extreme finite ribbon folding without imposing constant width.
    widths=np.clip(physical_width,7*(size/440),50*(size/440))
    q,material_u=arclength_resample(q,u)
    widths=np.interp(material_u,u,widths)
    strands=[arclength_resample(s,u) for s in deformed[3:]]
    arc=np.r_[0.,np.linalg.norm(np.diff(q,axis=0),axis=1).cumsum()]
    tangent=np.gradient(q,axis=0)
    angle=np.unwrap(np.arctan2(tangent[:,1],tangent[:,0]))
    curvature=np.gradient(gaussian_filter1d(angle,3),arc)
    metrics={'arclength_pixels':float(arc[-1]),'absolute_turn_radians':float(np.abs(np.diff(angle)).sum()),
        'net_turn_radians':float(angle[-1]-angle[0]),'width_mean':float(widths.mean()),
        'width_coefficient_of_variation':float(widths.std()/widths.mean()),
        'width_min_max':[float(widths.min()),float(widths.max())],
        'max_abs_curvature_per_pixel':float(np.max(np.abs(curvature))),
        'max_adjacent_centerline_step_pixels':float(np.linalg.norm(np.diff(q,axis=0),axis=1).max()),
        'centerline_inside_frame':bool(((q>0)&(q<size)).all())}
    return {'centerline':q,'material_u':material_u,'widths':widths,'strands':strands,
        'initial_centerline':initial,'metrics':metrics,'pixel_scale_per_flow_unit':scale*size/440}
