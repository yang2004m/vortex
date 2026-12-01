import numpy as np
from scipy.ndimage import maximum_filter
from metrics import iou,matching
def decode(obj,boxes,threshold,c):
    result=[];yy,xx=np.mgrid[:14,:14];valid=(xx-6.5)**2+(yy-6.5)**2<6.9**2
    for a,b in zip(obj,boxes):
        # Continuous decoded coordinates are clipped only at output, never in regression loss.
        candidates=np.flatnonzero(((a>=maximum_filter(a,size=3,mode='constant',cval=-1))&(a>=threshold)&valid).flatten())
        candidates=sorted(candidates,key=lambda k:(-float(a.flat[k]),int(k)));kept=[]
        for k in candidates:
            xy=np.clip(b.reshape(-1,4)[k],0,1)*440
            if xy[2]<=xy[0] or xy[3]<=xy[1]:continue
            if kept and (iou([xy],[v['xyxy'] for v in kept])>c['nms_iou']).any():continue
            kept.append({'score':float(a.flat[k]),'xyxy':[float(v) for v in xy],'grid_index':int(k)})
            if len(kept)>=c['max_detections']:break
        result.append(kept)
    return result
def evaluate(pred,rows,real=False):
    tp=fp=fn=0;vals=[]
    for pp,r in zip(pred,rows):
        b=[v['xyxy'] for v in pp];gt=r.get('boxes',[]);n=matching(b,gt);tp+=n;fp+=len(b)-n;fn+=len(gt)-n
        if gt:vals.extend(iou(b,gt).max(0).tolist() if b else [0.]*len(gt))
    if real:return {'known_matches':tp,'known_targets':tp+fn,'known_recall':tp/max(1,tp+fn),'known_mean_best_iou':float(np.mean(vals)) if vals else None,'localization_f1':None,'limitation':'Potentially incomplete, previously inspected real development boxes; unmatched predictions are not certified false positives.'}
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'f1':2*tp/max(1,2*tp+fp+fn),'mean_best_iou':float(np.mean(vals)) if vals else None}
