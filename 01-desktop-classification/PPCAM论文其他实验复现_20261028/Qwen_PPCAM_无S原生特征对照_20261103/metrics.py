import numpy as np
from PIL import Image
from scipy.ndimage import label
from scipy.optimize import linear_sum_assignment
def map_boxes(a,threshold):
    # Preserve absolute map scale; no per-image min-max.
    a=np.asarray(Image.fromarray(a.astype('float32')).resize((440,440),Image.Resampling.BILINEAR))
    y,x=np.mgrid[:440,:440];valid=(x-219.5)**2+(y-219.5)**2<217**2
    lab,n=label((a>=threshold)&valid,structure=np.ones((3,3)))
    result=[]
    for k in range(1,n+1):
        yy,xx=np.where(lab==k)
        if len(xx):result.append({'score':float(a[yy,xx].mean()),'xyxy':[float(xx.min()),float(yy.min()),float(xx.max()+1),float(yy.max()+1)]})
    return sorted(result,key=lambda b:-b['score'])
def iou(pred,gt):
    if not len(pred) or not len(gt):return np.zeros((len(pred),len(gt)))
    p=np.asarray(pred,float);g=np.asarray(gt,float)
    lo=np.maximum(p[:,None,:2],g[None,:,:2]);hi=np.minimum(p[:,None,2:],g[None,:,2:])
    inter=np.maximum(hi-lo,0).prod(-1)
    union=np.maximum(p[:,2:]-p[:,:2],0).prod(-1)[:,None]+np.maximum(g[:,2:]-g[:,:2],0).prod(-1)[None]-inter
    return inter/np.maximum(union,1e-12)
def matching(pred,gt,threshold=.5):
    mat=iou(pred,gt)
    if not mat.size:return 0
    # Max cardinality first, IoU only breaks ties. An invalid match never displaces a valid one.
    valid=mat>=threshold;cost=-(valid.astype(float)*(min(mat.shape)+1)+mat*valid)
    a,b=linear_sum_assignment(cost);return int(valid[a,b].sum())
def evaluate(predictions,rows,threshold):
    tp=fp=fn=0;known_iou=[]
    for pred,r in zip(predictions,rows):
        boxes=map_boxes(pred,threshold);p=[b['xyxy'] for b in boxes];g=r['boxes'];n=matching(p,g)
        tp+=n;fp+=len(p)-n;fn+=len(g)-n
        if g:
            mat=iou(p,g);known_iou.extend(mat.max(0).tolist() if len(p) else [0.]*len(g))
    return {'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),
        'f1':2*tp/max(1,2*tp+fp+fn),'threshold':threshold,'iou_threshold':.5,
        'known_mean_best_iou':float(np.mean(known_iou)) if known_iou else None}
def classification(scores,labels):
    pred=np.asarray(scores)>=0;labels=np.asarray(labels,dtype=int);classes=[]
    for c in [0,1]:
        tp=int(((pred==c)&(labels==c)).sum());fp=int(((pred==c)&(labels!=c)).sum());fn=int(((pred!=c)&(labels==c)).sum())
        classes.append({'class':c,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),'f1':2*tp/max(1,2*tp+fp+fn),'support':int((labels==c).sum())})
    accuracy=float((pred==labels).mean())
    return {'accuracy':accuracy,'macro_f1':sum(x['f1'] for x in classes)/2,
        'weighted_f1':sum(x['f1']*x['support'] for x in classes)/max(1,len(labels)),
        'micro_f1':accuracy,'classes':classes}
