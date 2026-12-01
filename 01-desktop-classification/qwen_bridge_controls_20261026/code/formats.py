"""Output syntax and original-coordinate decoding only; no accuracy/F1 scoring."""
import json, math


def first_json(raw):
    text=raw.lstrip()
    if not text.startswith(('[','{')):
        return None,False,''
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
        if not valid:invalid+=1
        else:boxes.append([b[0]*width/1000,b[1]*height/1000,b[2]*width/1000,b[3]*height/1000])
    return {'boxes':boxes,'json_ok':True,'schema_ok':invalid==0,'invalid_boxes':invalid,'tail':tail}
