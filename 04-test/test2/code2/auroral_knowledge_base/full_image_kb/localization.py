"""Locate the principal auroral emission and retain spatially distinct bends."""

import math

import numpy as np
from numba import njit
from scipy import ndimage as ndi

from ridge import field, walk


def padded_box(points, size, padding=12, minimum=64):
    points=np.asarray(points)
    lo=points.min(axis=0)-padding
    hi=points.max(axis=0)+padding+1
    for axis in (0,1):
        extra=max(0,minimum-(hi[axis]-lo[axis]))/2
        lo[axis]-=extra
        hi[axis]+=extra
    return [int(max(0,math.floor(lo[0]))),int(max(0,math.floor(lo[1]))),
            int(min(size[0],math.ceil(hi[0]))),int(min(size[1],math.ceil(hi[1])))]


def emission_mask(image):
    h,w=image.shape
    yy,xx=np.ogrid[:h,:w]
    disk=(xx-(w-1)/2)**2+(yy-(h-1)/2)**2<(min(h,w)*.478)**2
    visible=ndi.binary_fill_holes(ndi.binary_closing(image>2,iterations=2))
    valid=ndi.distance_transform_edt(disk & visible)>=3
    hot_labels,hot_count=ndi.label(image>205)
    isolated_sources=np.zeros_like(valid)
    for label in range(1,hot_count+1):
        y,x=np.where(hot_labels==label)
        if len(x)<5:
            continue
        eigenvalues=np.linalg.eigvalsh(np.cov([x,y]))
        shape=math.sqrt(eigenvalues[-1]/max(eigenvalues[0],.1))
        radius=math.hypot(x.mean()-(w-1)/2,y.mean()-(h-1)/2)/(min(h,w)/2)
        if shape<1.7 and radius>.72 and max(x.ptp(),y.ptp())<32:
            isolated_sources[y,x]=True
    valid &= ~ndi.binary_dilation(isolated_sources,iterations=7)
    smooth=ndi.gaussian_filter(image,1.3)
    background=ndi.gaussian_filter(image,12)
    residual=smooth-background
    ridge,tangent=field(image,valid)
    if not valid.any():
        return np.zeros_like(valid),ridge,tangent,valid
    response=max(2.4,float(np.quantile(ridge[valid],.82)))
    threshold=max(4.5,float(np.quantile(residual[valid],.74)))
    signal=((residual>threshold) | (ridge>response)) & valid
    signal=ndi.binary_closing(signal,iterations=2)
    signal=ndi.binary_opening(signal,iterations=1) & valid
    labels,count=ndi.label(signal)
    kept=np.zeros_like(signal)
    for label in range(1,count+1):
        y,x=np.where(labels==label)
        if len(x)<32:
            continue
        covariance=np.cov(np.array([x,y]))
        eigenvalues=np.linalg.eigvalsh(covariance)
        elongation=math.sqrt(eigenvalues[-1]/max(eigenvalues[0],.1))
        compactness=len(x)/max(1,(x.max()-x.min()+1)*(y.max()-y.min()+1))
        peak=float(np.quantile(image[y,x],.96))
        # Compact saturated sources and long straight thin tracks are common distractors.
        if (elongation>13 and eigenvalues[0]<2.8) or (len(x)<180 and elongation<1.8 and peak>246 and compactness>.48):
            continue
        kept[y,x]=True
    kept=ndi.binary_closing(ndi.binary_dilation(kept,iterations=2),iterations=2) & valid
    return kept,ridge,tangent,valid


@njit(nogil=True)
def bend_proposals(image,ridge,tangent,mask,seeds,threshold):
    candidates=np.zeros((len(seeds),65,2),np.float32)
    lengths=np.zeros(len(seeds),np.int64)
    scores=np.zeros(len(seeds))
    for i,seed in enumerate(seeds):
        y,x=seed
        angle=tangent[y,x]
        a=walk(ridge,tangent,x,y,angle,threshold)
        b=walk(ridge,tangent,x,y,angle+math.pi,threshold)
        full=np.concatenate((b[:0:-1],a))
        if len(full)<12:
            continue
        center=len(b)-1
        start=max(0,center-25)
        stop=min(len(full),center+26)
        path=full[start:stop]
        if len(path)<12:
            continue
        strength,inside,turn,net=0.,0.,0.,0.
        previous=math.atan2(path[4,1]-path[0,1],path[4,0]-path[0,0])
        for j in range(len(path)):
            px,py=path[j]
            xx,yy=int(px+.5),int(py+.5)
            strength+=ridge[yy,xx]
            inside+=mask[yy,xx]
            if j+4<len(path):
                direction=math.atan2(path[j+4,1]-py,path[j+4,0]-px)
                delta=(direction-previous+math.pi)%(2*math.pi)-math.pi
                turn+=abs(delta)
                net+=delta
                previous=direction
        n=len(path)
        if inside/n<.78:
            continue
        radial=math.hypot(x-(image.shape[1]-1)/2,y-(image.shape[0]-1)/2)/(min(image.shape)/2)
        quality=(.5+min(turn,7.)*.52+min(abs(net),5.)*.3)
        quality*=min(1.4,(strength/n/max(2.,threshold*3))**.22)
        quality*=min(1.15,n/24)*max(.2,1-.8*max(0.,radial-.6))
        candidates[i,:n]=path
        lengths[i]=n
        scores[i]=quality
    return candidates,lengths,scores


def overlap(a,b):
    x1,y1=max(a[0],b[0]),max(a[1],b[1])
    x2,y2=min(a[2],b[2]),min(a[3],b[3])
    area=max(0,x2-x1)*max(0,y2-y1)
    return area/max(1,min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1])))


def locate_emission(original):
    h,w=original.shape
    image=original.reshape(h//2,2,w//2,2).mean(axis=(1,3),dtype=np.float32)
    mask,ridge,tangent,valid=emission_mask(image)
    labels,count=ndi.label(mask)
    components=[]
    for label in range(1,count+1):
        y,x=np.where(labels==label)
        if len(x)<65:
            continue
        score=float(np.sqrt(np.clip(ridge[y,x],0,None)).sum())
        components.append((score,label,x,y))
    components.sort(key=lambda item:item[0],reverse=True)
    if not components:
        y,x=np.where(valid)
        if not len(x):
            return dict(overview=[0,0,w,h],regions=[],coverage=None,components=0)
        box=padded_box(np.column_stack((x*2,y*2)),(w,h),2)
        return dict(overview=box,regions=[],coverage=None,components=0)
    selected=[c for c in components if c[0]>=components[0][0]*.1][:5]
    x=np.concatenate([c[2] for c in selected])
    y=np.concatenate([c[3] for c in selected])
    overview=padded_box(np.column_stack((x*2,y*2)),(w,h),12,96)
    target_labels={c[1] for c in selected}
    target=np.isin(labels,list(target_labels))
    regions=[]
    for i,(_,label,x,y) in enumerate(selected[:3],1):
        box=padded_box(np.column_stack((x*2,y*2)),(w,h),12,80)
        regions.append(dict(kind='emission',title=f'发光结构 {i}',box_xyxy=box,trace_xy=[],
                            localization_score=round(selected[i-1][0],2),
                            why='覆盖这一片连续发光结构及周边暗背景，保留入弧、转折和出弧，供完整判读。'))
    seeds=[]
    for y0 in range(0,image.shape[0],7):
        for x0 in range(0,image.shape[1],7):
            tile=ridge[y0:y0+7,x0:x0+7]*target[y0:y0+7,x0:x0+7]
            yy,xx=np.unravel_index(tile.argmax(),tile.shape)
            if tile[yy,xx]>1.2:
                seeds.append((float(tile[yy,xx]),y0+yy,x0+xx))
    seeds.sort(reverse=True)
    positions=np.array([(y,x) for _,y,x in seeds[:280]],np.int64).reshape((-1,2))
    floor=max(.55,float(np.quantile(ridge[target],.7))*.14)
    paths,lengths,scores=bend_proposals(image,ridge,tangent,target,positions,floor)
    bends=[]
    for index in np.argsort(scores)[::-1]:
        if scores[index]<=0:
            break
        path=paths[index,:lengths[index]]*2+.5
        box=padded_box(path,(w,h),19,96)
        if any(overlap(box,r['box_xyxy'])>.68 for r in bends):
            continue
        bends.append(dict(kind='bend',title=f'弯折候选 {len(bends)+1}',box_xyxy=box,
                          trace_xy=np.rint(path).astype(int).tolist(),
                          localization_score=round(float(scores[index]),3),
                          why='沿主要发光区追踪亮脊，并保留转折前后的路径。这个框是待判读候选，需要检查是否围绕同一中心内收。'))
        if len(bends)>=5:
            break
    a,b,c,d=overview
    coverage=float(target[b//2:(d+1)//2,a//2:(c+1)//2].sum()/max(1,target.sum()))
    return dict(overview=overview,regions=regions+bends,components=len(selected),coverage=round(coverage,4))
