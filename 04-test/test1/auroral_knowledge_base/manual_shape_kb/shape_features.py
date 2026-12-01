"""Measure the visible structure inside a user's fixed rectangle."""

from pathlib import Path
import math
import sys

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'full_image_kb'))
from ridge import field, inspect_paths


def position(point,size):
    x,y=point
    column=min(2,max(0,int(x*3/size[0])))
    row=min(2,max(0,int(y*3/size[1])))
    return [['左上','上侧','右上'],['左侧','中部','右侧'],['左下','下侧','右下']][row][column]


def measure(crop):
    original=np.array(crop.convert('L'),np.float32)
    h,w=original.shape
    scale=min(1.,96/max(w,h))
    width,height=max(12,round(w*scale)),max(12,round(h*scale))
    sx,sy=width/w,height/h
    scaled=np.array(Image.fromarray(original).resize((width,height),Image.Resampling.BILINEAR))
    pad=14
    image=np.pad(scaled,pad,mode='edge')
    valid=np.zeros_like(image,dtype=bool)
    valid[pad+2:pad+height-2,pad+2:pad+width-2]=True
    ridge,tangent=field(image,valid)
    strongest=float(np.quantile(ridge[valid],.93))
    threshold=max(.48,strongest*.14)
    seeds=[]
    for y in range(pad+2,pad+height-2,5):
        for x in range(pad+2,pad+width-2,5):
            tile=ridge[y:y+5,x:x+5]
            yy,xx=np.unravel_index(tile.argmax(),tile.shape)
            if tile[yy,xx]>max(.7,strongest*.22):
                seeds.append((float(tile[yy,xx]),y+yy,x+xx))
    seeds.sort(reverse=True)
    starts=np.array([(y,x) for _,y,x in seeds[:110]],np.int64).reshape((-1,2))
    score,path,facts,windows,supported=inspect_paths(image,ridge,tangent,starts,threshold,68)
    if len(path):
        trace=np.array([np.clip((path[:,0]-pad)/sx,0,w-1),np.clip((path[:,1]-pad)/sy,0,h-1)]).T
        inner=[float(np.clip((facts[7]-pad)/sx,0,w-1)),float(np.clip((facts[8]-pad)/sy,0,h-1))]
        path_eigen=np.linalg.eigvalsh(np.cov(trace.T))
        path_elong=math.sqrt(path_eigen[-1]/max(path_eigen[0],.25))
        length=float(np.linalg.norm(np.diff(trace,axis=0),axis=1).sum())
    else:
        trace=np.empty((0,2))
        inner=[w/2,h/2]
        path_elong,length=1.,0.
    smooth=ndi.gaussian_filter(original,1)
    lo,hi=np.quantile(smooth,[.15,.95])
    weights=np.maximum(smooth-(lo+(hi-lo)*.35),0)
    y,x=np.indices(original.shape)
    total=float(weights.sum())
    if total>1:
        center=np.array([(x*weights).sum()/total,(y*weights).sum()/total])
        dx,dy=x-center[0],y-center[1]
        covariance=np.array([[(weights*dx*dx).sum(),(weights*dx*dy).sum()],
                             [(weights*dx*dy).sum(),(weights*dy*dy).sum()]])/total
        eig,axes=np.linalg.eigh(covariance)
        elong=math.sqrt(eig[-1]/max(eig[0],.25))
        axis=axes[:,-1]
        angle=math.degrees(math.atan2(axis[1],axis[0]))%180
    else:
        elong,angle=1.,0.
    orientation='横向' if angle<22.5 or angle>157.5 else '纵向' if 67.5<angle<112.5 else '左上—右下斜向' if angle<=67.5 else '左下—右上斜向'
    return dict(width=w,height=h,contrast=round(float(hi-lo),1),
                saturation=round(float((original>=247).mean()),3),
                foreground_elongation=round(elong,2),path_elongation=round(path_elong,2),
                orientation=orientation,trace_xy=np.round(trace.astype(np.float64),1).tolist(),
                inner_xy=[round(v,1) for v in inner],inner_position=position(inner,(w,h)),
                start_position=position(trace[0],(w,h)) if len(trace) else None,
                end_position=position(trace[-1],(w,h)) if len(trace) else None,
                path_length_px=round(length),turn_deg=round(math.degrees(facts[0])),
                same_turn_fraction=round(float(facts[1]),2),
                inner_contrast=round(float(facts[3]),1),
                around_inner_deg=round(math.degrees(facts[9])),
                parent_same_turn_fraction=round(float(facts[10]),2),
                endpoint_radius_ratio=round(float(facts[12]),2),
                rank_score=round(float(score),3),path_windows=int(windows))


def geometric_type(features):
    f=features
    spiral=(f['turn_deg']>=250 and f['around_inner_deg']>=250
            and f['same_turn_fraction']>=.77 and f['inner_contrast']>=8
            and f['endpoint_radius_ratio']<.7)
    if spiral and f['foreground_elongation']<2.35:
        return 'V01'
    if f['foreground_elongation']>=1.85 and (f['path_elongation']>=2 or f['foreground_elongation']>=2.3):
        return 'V03'
    return 'V02'


def evidence(features,code):
    f=features
    if f['path_length_px']<8:
        return ('截图中有局部发光结构，但连续亮脊较难提取。该框由你手工选为涡旋，当前形态依据较弱，需结合周边图复核。',
                '亮脊连续性不足。',True)
    route=(f"从截图{f['start_position']}沿{f['orientation']}亮脊观察，"
           f"追踪路径在局部弯曲后延伸到{f['end_position']}，累计净转角约 {f['turn_deg']}°。")
    inner=(f"路径{f['inner_position']}内侧采样区比脊线均值暗约 {f['inner_contrast']:.0f} 级灰度，可见局部亮暗分隔。"
           if f['inner_contrast']>=10 else f"{f['inner_position']}内侧的亮暗分隔较弱，卷心位置不够清楚。")
    reverse=f['parent_same_turn_fraction']<.55 and f['turn_deg']<240
    strong=(170<=f['turn_deg']<=360 and f['same_turn_fraction']>=.7 and f['inner_contrast']>=10
            and f['around_inner_deg']>=170 and f['endpoint_radius_ratio']<.85
            and f['contrast']>=35 and f['saturation']<.4 and not reverse)
    if code=='V01':
        strong=strong and f['around_inner_deg']>=230 and f['endpoint_radius_ratio']<.7
    descriptions={
        'V01':'亮脊持续向同一局部暗隙转入，内段相对外段收拢，支持螺旋状外观。',
        'V02':'弯头和折回段集中在较小范围，局部亮脊与内侧暗隙相邻，支持紧凑卷曲外观。',
        'V03':'发光脊沿长轴拉伸，返回段与来弧在狭长暗隙两侧靠近，支持拉长卷曲外观。',
    }
    shape_basis={
        'V01':f"提取路径的净转角约 {f['turn_deg']}°，结合实图参照，整体外观建议归为螺旋状。",
        'V02':f"亮区长短轴比约 {f['foreground_elongation']:.1f}，弯折集中在截图中的一小处，建议归为紧凑卷曲状。",
        'V03':f"亮区长短轴比约 {f['foreground_elongation']:.1f}，整体沿{f['orientation']}拉伸，建议归为拉长卷曲状。",
    }
    explanation=descriptions[code] if strong else shape_basis[code]+'该处采用你的涡旋标注，当前像素中的内侧连接仍需结合周边图核对。'
    limits=[]
    if f['saturation']>=.22:
        limits.append('局部白亮区域较多，细脊连接被高灰度覆盖。')
    if f['contrast']<35:
        limits.append('局部对比较低，较暗返回段不易分辨。')
    if reverse:
        limits.append('路径上存在反向弯折，需核对 S/Z 形折返与内卷的区别。')
    if f['turn_deg']>360:
        limits.append('追踪路径转角超过一周，可能涉及自靠近或支路连接，需复核路径。')
    if min(f['width'],f['height'])<30:
        limits.append('原截图较小，放大显示仍受原始分辨率限制。')
    if not strong:
        limits.append('内侧返回段或卷心连接尚不稳定，形态为建议分类。')
    return route+inner+explanation,''.join(limits),not strong
