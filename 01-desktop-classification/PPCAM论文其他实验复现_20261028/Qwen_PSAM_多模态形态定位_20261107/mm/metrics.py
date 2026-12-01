import torch
from .model import boxes,valid_grid

def classification(labels,preds):
    known=[(int(y),int(p)) for y,p in zip(labels,preds) if y in [0,1]]
    matrix=[[sum(y==i and p==j for y,p in known) for j in range(2)] for i in range(2)];rows=[]
    for i in range(2):
        tp=matrix[i][i];fp=sum(matrix[j][i] for j in range(2) if j!=i);fn=sum(matrix[i][j] for j in range(2) if j!=i)
        precision=tp/(tp+fp) if tp+fp else 0.;recall=tp/(tp+fn) if tp+fn else 0.;f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.
        rows.append(dict(label=i,precision=precision,recall=recall,f1=f1,support=tp+fn))
    n=len(known);acc=(matrix[0][0]+matrix[1][1])/n if n else None
    return dict(images=n,confusion_matrix=matrix,classes=rows,macro_f1=sum(r['f1'] for r in rows)/2 if n else None,
                weighted_f1=sum(r['f1']*r['support'] for r in rows)/n if n else None,micro_f1=acc,accuracy=acc)

def iou(p,g):
    inter=max(0,min(p[2],g[2])-max(p[0],g[0]))*max(0,min(p[3],g[3])-max(p[1],g[1]))
    a=max(0,p[2]-p[0])*max(0,p[3]-p[1]);b=max(0,g[2]-g[0])*max(0,g[3]-g[1])
    return inter/max(a+b-inter,1e-9)

def first_valid(o,c):
    k=len(o['class_score']);bb=boxes(o['boxes'],c).reshape(k,196,4).float().clamp(0,1)
    scores=o['objectness'].sigmoid().float().flatten(1).masked_fill(~valid_grid(bb.device)[None],-1)
    result=[]
    for i in range(k):
        sc,order=torch.sort(scores[i],descending=True,stable=True);pred=[]
        for score,ix in zip(sc.cpu().tolist(),order.cpu().tolist()):
            if score<c['threshold']:break
            b=bb[i,ix].cpu().tolist()
            if b[2]>b[0] and b[3]>b[1]:pred=[dict(xyxy_normalized=b,score=score,grid_index=ix)];break
        result.append(pred)
    return result,bb

def summarize(rows,synthetic=False):
    result={'classification':classification([r['label'] for r in rows],[r['classification_prediction'] for r in rows])}
    if synthetic:
        assert all(r['domain']=='synthetic' and r['label'] in [0,1] for r in rows)
        tp=fp=fn=0;ious=[];negative_boxes=0;negatives=0
        for r in rows:
            pp=r['predictions'];gt=r['ground_truth_normalized']
            assert len(gt)==r['label'] and len(pp)<=1
            if gt:
                v=iou(pp[0]['xyxy_normalized'],gt[0]) if pp else 0.;ious.append(v)
                if pp and v>=.5:tp+=1
                else:fn+=1;fp+=int(bool(pp))
            else:fp+=int(bool(pp));negative_boxes+=int(bool(pp));negatives+=1
        result['synthetic_localization']=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp) if tp+fp else 0.,recall=tp/(tp+fn) if tp+fn else 0.,
             f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,positive_mean_iou=sum(ious)/len(ious) if ious else None,
             negative_box_rate=negative_boxes/negatives if negatives else None,matching='single fixed prediction; IoU>=0.5; incorrect positive box counts FP+FN')
    else:result['localization_note']='No real localization metrics: no complete reviewed box ground truth supplied to this run.'
    return result
