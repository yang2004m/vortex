"""Fixed image-only local contrast normalization; no GT, fitting, crop or warp."""
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

VERSION='masked-lcn-v1'
SIGMA_FRACTION=.04
NOISE_FLOOR=.03
CLIP=3.

def field(size):
    yy,xx=np.mgrid[:size,:size];c=(size-1)/2
    return (xx-c)**2+(yy-c)**2 <= (size*.49)**2

def normalize(image):
    """CHW RGB float32[0,1] -> same coordinates/range; retain outside circle."""
    arr=np.asarray(image,np.float32)
    assert arr.ndim==3 and arr.shape[0]==3 and arr.shape[1]==arr.shape[2]
    assert np.isfinite(arr).all() and arr.min()>=0 and arr.max()<=1
    size=arr.shape[-1];mask=field(size);weight=mask.astype(np.float64)
    y=np.einsum('c,chw->hw',np.array([.2126,.7152,.0722]),arr.astype(np.float64))
    sigma=SIGMA_FRACTION*size
    support=gaussian_filter(weight,sigma,mode='constant',cval=0,truncate=3.)
    den=np.maximum(support,1e-12)
    mean=gaussian_filter(y*weight,sigma,mode='constant',cval=0,truncate=3.)/den
    second=gaussian_filter(y*y*weight,sigma,mode='constant',cval=0,truncate=3.)/den
    variance=np.maximum(second-mean*mean,0.)
    z=(arr.astype(np.float64)-mean[None])/np.sqrt(variance[None]+NOISE_FLOOR**2)
    result=np.where(mask[None],.5+np.clip(z,-CLIP,CLIP)/(2*CLIP),arr).astype(np.float32)
    assert np.isfinite(result).all() and result.min()>=0 and result.max()<=1
    assert np.array_equal(result[:,~mask],arr[:,~mask])
    return result

def transform(images,enabled):
    assert images.device.type=='cpu' and images.dtype==torch.float32 and images.ndim==4
    if not enabled:return images
    return torch.from_numpy(np.stack([normalize(a.numpy()) for a in images]))
