import json, math


def first_json(raw):
    text=raw.lstrip()
    if not text.startswith(('[','{')):
        return None, False, ''
    try:
        value,end=json.JSONDecoder().raw_decode(text)
        return value,True,text[end:]
    except (ValueError,TypeError):
        return None,False,''


def decode_boxes(raw,width,height):
    value,ok,tail=first_json(raw)
    if not ok or not isinstance(value,list):
        return {'boxes':[],'json_ok':ok,'schema_ok':False,'invalid_boxes':0,'tail':tail}
    boxes=[];invalid=0
    for b in value:
        valid=(isinstance(b,list) and len(b)==4 and all(not isinstance(x,bool) and isinstance(x,(float,int)) and math.isfinite(x) for x in b)
               and 0<=b[0]<b[2]<=1000 and 0<=b[1]<b[3]<=1000)
        if not valid:
            invalid+=1
        else:
            boxes.append([b[0]*width/1000,b[1]*height/1000,b[2]*width/1000,b[3]*height/1000])
    return {'boxes':boxes,'json_ok':True,'schema_ok':invalid==0,'invalid_boxes':invalid,'tail':tail}


def iou(a,b):
    inter=max(0.,min(a[2],b[2])-max(a[0],b[0]))*max(0.,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter
    return inter/union if union>0 else 0.


def match(pred,gt,threshold=.5):
    pairs=sorted([(iou(p,g),i,j) for i,p in enumerate(pred) for j,g in enumerate(gt)],key=lambda x:(-x[0],x[1],x[2]))
    usedp=set();usedg=set();hits=[]
    for score,i,j in pairs:
        if score>threshold and i not in usedp and j not in usedg:
            usedp.add(i);usedg.add(j);hits.append({'prediction':i,'gt':j,'iou':score})
    return {'tp':len(hits),'fp':len(pred)-len(hits),'fn':len(gt)-len(hits),'matches':hits,
            'missed_gt':[j for j in range(len(gt)) if j not in usedg],
            'unmatched_prediction':[i for i in range(len(pred)) if i not in usedp]}


def aggregate(rows):
    tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows)
    return {'images':len(rows),'tp':tp,'fp':fp,'fn':fn,'precision':tp/(tp+fp) if tp+fp else None,
            'recall':tp/(tp+fn) if tp+fn else None,'f1':2*tp/(2*tp+fp+fn) if tp+fn else None}


def grouped(predictions,labels,threshold=.5):
    allrows=[];single=[];multi=[];negative=[];details=[]
    for image_id,record in labels.items():
        row=predictions[image_id];pred=row['boxes'];gt=record['boxes'];score=match(pred,gt,threshold)
        allrows.append(score)
        if len(gt)==1:
            single.append(score)
        elif len(gt)>1:
            hit=any(iou(p,g)>threshold for p in pred for g in gt)
            multi.append({'tp':int(hit),'fn':int(not hit),'fp':int(not hit and bool(pred))})
        else:
            negative.append({'predicted_boxes':len(pred),'empty':not pred and row['schema_ok']})
        details.append({'id':image_id,'gt_count':len(gt),'prediction_count':len(pred),**score})
    return {'all_targets':aggregate(allrows),'single':aggregate(single),'multi_any_hit':aggregate(multi),
            'negative':{'images':len(negative),'FP_per_image':sum(r['predicted_boxes'] for r in negative)/len(negative) if negative else None,
                        'valid_empty_rate':sum(r['empty'] for r in negative)/len(negative) if negative else None},'details':details}
