"""Warp finite material emission fields, not a blurred uniform centerline stroke."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scene_geometry import base_y, inverse_map

def render(g,p,index,size):
    rng=np.random.default_rng(p['seed']+50000)
    material=inverse_map(g,p,size)
    x,y=material[...,0],material[...,1]
    u=(x-p['initial_x_range'][0])/np.ptp(p['initial_x_range'])
    knots=np.linspace(-.4,1.4,45)
    variation=gaussian_filter1d(rng.uniform(.1,1.7,len(knots)),.8)
    intensity=np.interp(u,knots,variation)
    # Coherent smooth ribbon corrugation in material coordinates, not independent point noise.
    corrugation=.014*np.sin(18*x+.8)+.009*np.sin(32*x+1.4)+.006*np.sin(49*x)
    d=y-base_y(x,p)-corrugation
    width=p['width_unit']*(.75+.25*np.sin(3*x+.9)+.35*np.exp(-((x-.28)/.4)**2))
    ridge=np.exp(-.5*(d/(width*.21))**2)
    wing=np.exp(-.5*((d-width*.7)/(width*1.2))**2)
    envelope=np.exp(-((x/2.05)**8))
    nodes=.45+1.5*np.exp(-((x-.25)/.43)**2)+.65*np.exp(-((x+1.05)/.4)**2)
    emission=(.7*ridge+.42*wing)*intensity*nodes*envelope
    # Long faint, displaced sheets and split strands share the same flow.
    nearby=np.zeros_like(emission)
    for offset,gain,spread in [(.58,.19,.17),(-.71,.10,.22),(1.10,.09,.21)]:
        center=offset+.09*np.sin(2.2*x+offset)
        gate=.25+.75*np.exp(-((x-rng.uniform(-1,1))/1.15)**2)
        nearby+=gain*np.exp(-.5*((d-center)/spread)**2)*gate
    for offset,gain in [(.19,.12),(.32,.065),(-.16,.07)]:
        emission+=gain*np.exp(-.5*((d-offset)/(width*.12+.012))**2)*intensity*envelope
    # Spatially correlated texture modulates the sheet rather than creating the geometry.
    noise=rng.normal(size=(size,size))
    texture=gaussian_filter(noise,(1.5,5.0)); texture/=max(texture.std(),1e-6)
    emission*=np.clip(1+.17*texture,.35,1.6)
    emission+=nearby*(.85+.15*np.sin(26*x+3*y))
    emission=gaussian_filter(emission,1.45*size/440)
    emission+=.20*gaussian_filter(emission,5)+.12*gaussian_filter(emission,15)
    bg=gaussian_filter(noise,22); bg/=max(bg.std(),1e-6)
    yy,xx=np.mgrid[:size,:size]; r=np.hypot(xx-(size-1)/2,yy-(size-1)/2)/(size/2)
    bg=np.clip([10,17,9,20,13][index%5]+3*bg+6*r,3,45)
    exposure=[110,152,90,175,130][index%5]
    signal=bg+(255-bg)*(1-np.exp(-exposure*emission/220))
    signal+=rng.normal(0,.8,signal.shape)
    window=np.clip((1-r)*size/2,0,1)
    signal=np.uint8(np.clip(signal*window,0,255))
    mask=np.uint8(((np.abs(d)<width*.65)&(envelope>.1)&(r<.99))*255)
    inside=signal[r<.95]
    rp={'algorithm':'inverse RK4 sampling of finite emitting sheets; asymmetric core, broad wings, adjacent material sheets, PSF',
        'exposure':exposure,'texture_modulation':.17,'nearby_sheets':3,'psf_sigma_pixels':1.45*size/440,
        'no_real_pixels_used':True,'mask_scope':'whole principal material ribbon only; excludes nearby sheets; not localized vortex truth'}
    metrics={'percentiles_10_50_90_99':np.percentile(inside,[10,50,90,99]).tolist(),
        'saturated_fraction':float(np.mean(inside>=250)),'mask_fraction':float(np.mean(mask>0))}
    return signal,mask,rp,metrics
