"""Arc-integrated asymmetric emission plus advected filaments and diffuse PSF components."""
import numpy as np
from scipy.ndimage import gaussian_filter,gaussian_filter1d,shift
from PIL import Image,ImageDraw
from flow_geometry import normal

def smooth_profile(rng,u,low=.3,high=1.2):
    knots=np.linspace(0,1,12)
    values=gaussian_filter1d(rng.uniform(low,high,len(knots)),.65)
    return np.interp(u,knots,values)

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
        yy,xx=np.mgrid[y0:y1,x0:x1]
        dx,dy=xx-cx,yy-cy
        t=dx*tangent[i,0]+dy*tangent[i,1]
        n=dx*no[i,0]+dy*no[i,1]
        shift=0 if asymmetry is None else asymmetry[i]*sigma
        cross=.55*np.exp(-.5*(n/sigma)**2)+.45*np.exp(-.5*((n-shift)/(.56*sigma))**2)
        field[y0:y1,x0:x1]+=b*ds[i]/(np.sqrt(2*np.pi)*st)*np.exp(-.5*(t/st)**2)*cross
    return field

def tube_mask(q,widths,size):
    ss=2
    mask=Image.new('L',(size*ss,size*ss))
    d=ImageDraw.Draw(mask)
    no=normal(q)
    polygon=np.r_[q+no*widths[:,None]/2,(q-no*widths[:,None]/2)[::-1]]
    d.polygon([tuple(v*ss) for v in polygon],fill=255)
    return np.asarray(mask.resize((size,size),Image.Resampling.LANCZOS),dtype=np.float32)/255

def render(geometry,params,index,size=440):
    rng=np.random.default_rng(params['seed']+800000)
    q,u,w=geometry['centerline'],geometry['material_u'],geometry['widths']
    brightness=smooth_profile(rng,u,.25,1.3)
    nodes=[]
    for _ in range(3):
        loc=float(rng.uniform(.15,.85));sigma=float(rng.uniform(.025,.09));gain=float(rng.uniform(.3,1.3))
        brightness+=gain*np.exp(-.5*((u-loc)/sigma)**2)
        nodes.append({'material_center':loc,'material_sigma':sigma,'amplitude':gain})
    # Thin stretched tails are fainter, not uniformly white laser-like strokes.
    brightness*=np.clip((w/np.median(w))**.55,.45,1.65)
    brightness*=.30+.70*np.sin(np.pi*np.clip(u,.0,1))**.40
    brightness*=np.array([150,190,145,120,170])[index%5]
    asymmetric=.24*np.sin(8*u+rng.uniform(0,6.28))+.10*np.sin(17*u+rng.uniform(0,6.28))
    body=splat_curve(q,w,brightness,size,asymmetric)
    filament_light=np.zeros_like(body)
    filament_mask=np.zeros_like(body)
    filament_params=[]
    for j,(strand,su) in enumerate(geometry['strands']):
        gate_center=float(rng.uniform(.25,.75));gate_sigma=float(rng.uniform(.12,.25))
        gate=.12+.88*np.exp(-.5*((su-gate_center)/gate_sigma)**2)
        thin_width=np.interp(su,u,w)*rng.uniform(.07,.15)
        thin_width=np.clip(thin_width,1.0,4.0)*size/440
        gain=float(rng.uniform(.035,.10))*(1.35 if index==4 else 1.)
        light=np.interp(su,u,brightness)*gate*gain
        filament_light+=splat_curve(strand,thin_width,light,size)
        filament_mask=np.maximum(filament_mask,tube_mask(strand,thin_width,size))
        filament_params.append({'gate_center':gate_center,'gate_sigma':gate_sigma,'relative_intensity':gain})
    texture=gaussian_filter(rng.normal(0,1,(size,size)).astype('float32'),(2.5,5.0))
    texture/=max(texture.std(),1e-6)
    emission=np.maximum(body*(1+.08*texture)+filament_light,0)
    halo=gaussian_filter(body,3.2)*.13+gaussian_filter(body,10)*.19+gaussian_filter(body,21)*.09
    emission+=halo
    # Weak directional diffuse extensions form a curtain around the advected band.
    angle=params['rotation']+.55
    curtain=np.zeros_like(body)
    for distance in [9,18,30,45]:
        curtain+=shift(gaussian_filter(body,(3,7)),
            (distance*np.sin(angle),distance*np.cos(angle)),order=1,mode='constant')*(.09*np.exp(-distance/35))
    emission+=curtain
    low=gaussian_filter(rng.normal(0,1,(size,size)).astype('float32'),20)
    low/=max(low.std(),1e-6)
    yy,xx=np.mgrid[:size,:size]
    radius=np.hypot(xx-(size-1)/2,yy-(size-1)/2)
    fov=np.clip((size/2-radius)/1.4,0,1)
    bg=np.clip(11+3*low+6*(yy/size),3,28)
    exposure=[1.45,1.60,1.45,1.85,1.65][index%5]
    image=bg+(255-bg)*(-np.expm1(-exposure*emission/235))
    image+=rng.normal(0,.48,(size,size))
    image=np.clip(image*fov,0,255).astype('uint8')
    mask=np.maximum(tube_mask(q,w,size),filament_mask)
    params_render={'brightness_nodes':nodes,'filaments':filament_params,'exposure':exposure,
        'core_profile':'asymmetric narrow ridge plus broad normal emission, integrated along arclength',
        'halo_sigma_pixels':[3.2,10,21],'background':'low-amplitude spatially correlated sensor background, circular observation window',
        'stars_ground_text_bright_disks_added':False}
    inside=radius<size*.48
    metrics={'inside_p10_p50_p90_p99':np.percentile(image[inside],[10,50,90,99]).tolist(),
        'saturated_fraction':float(np.mean(image[inside]>=250)),
        'core_area_fraction':float(np.mean(mask>=.5)),'max_pixel':int(image.max()),
        'core_inside_observation_window':bool(np.all(radius[mask>=.5]<size/2-1))}
    return image,(mask*255).astype('uint8'),params_render,metrics
