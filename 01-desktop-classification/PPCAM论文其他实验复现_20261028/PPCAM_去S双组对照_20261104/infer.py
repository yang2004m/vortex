import argparse,shutil,time,traceback
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw
from common import ROOT,read,write,append,verify,sha,budget,state_digest,utc
from runtime import cuda,memory
from network import Model,valid_grid
from stable_api import transforms

def decode(obj,w,h,threshold):
    probability=cv2.resize(np.asarray(obj,np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
    grid=valid_grid('cpu').numpy().reshape(20,20).astype(np.uint8)
    valid=cv2.resize(grid,(w,h),interpolation=cv2.INTER_NEAREST)>0
    lo,hi=float(probability[valid].min()),float(probability[valid].max())
    norm=np.zeros_like(probability)
    if hi>lo:norm[valid]=(probability[valid]-lo)/(hi-lo)
    n,_,stats,_=cv2.connectedComponentsWithStats(((norm>threshold)&valid).astype(np.uint8),connectivity=8)
    boxes=[]
    for left,top,wi,he,area in stats[1:]:
        boxes.append({'xyxy':[float(left),float(top),float(left+wi),float(top+he)],'area_pixels':int(area),'maximum_valid_objectness':hi})
    boxes.sort(key=lambda r:-r['area_pixels'])
    return boxes[:1],probability,boxes

def overlay(image,heat):
    a=np.array(image.convert('RGB'));h,w=a.shape[:2];heat=cv2.resize(heat,(w,h),interpolation=cv2.INTER_LINEAR)
    color=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    return Image.fromarray(np.uint8(.55*a+.45*color))

def main(run,arm,dev=None):
    run=Path(run);out=run/arm;dev=dev or cuda();c=read(ROOT/'config.json');verify(read(run/'source_binding.json'))
    tr=read(out/'training_receipt.json');assert tr['status']=='PASS' and not tr['fixture_only']
    assert not (out/'predictions.json').exists(),'Duplicate inference is not automatic'
    cp=torch.load(out/'real_final.pt',map_location='cpu',weights_only=False)
    assert cp['phase']=='real' and cp['epoch']==c['real_epochs']
    m=Model(c);m.load_state_dict(cp['model'],strict=True);del cp;m.eval().requires_grad_(False)
    initial=state_digest(m);assert initial==tr['final_state_sha256'];m.to(dev)
    rows=read(ROOT/'data/targets.json');tf=transforms(False);records=[];started=time.time()
    (out/'raw').mkdir(exist_ok=False);(out/'panels').mkdir(exist_ok=False)
    try:
        with torch.inference_mode():
            for r in rows:
                budget(run,started);assert sha(r['image'])==r['image_sha256']
                with Image.open(r['image']) as im:image=im.convert('RGB')
                w,h=image.size;o=m(tf(image)[None].to(dev))
                obj=o['objectness'][0,0].sigmoid().cpu().numpy();p=o['P'][0].cpu().numpy()
                assert np.isfinite(obj).all() and np.isfinite(p).all()
                pred,heat,allboxes=decode(obj,w,h,c['heatmap_threshold'])
                valid=valid_grid('cpu').numpy().reshape(20,20);pn=np.zeros_like(p)
                if p[valid].max()>p[valid].min():pn[valid]=(p[valid]-p[valid].min())/(p[valid].max()-p[valid].min())
                boxed=image.copy();hm=overlay(image,heat*cv2.resize(valid.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST))
                for pic in [boxed,hm]:
                    draw=ImageDraw.Draw(pic)
                    for b in pred:draw.rectangle(tuple(b['xyxy']),outline=(255,170,0),width=3)
                boxed.save(out/'panels'/(r['id']+'_box.jpg'),quality=92);hm.save(out/'panels'/(r['id']+'_heat.jpg'),quality=92)
                overlay(image,pn).save(out/'panels'/(r['id']+'_P.jpg'),quality=92)
                np.savez_compressed(out/'raw'/(r['id']+'.npz'),objectness=obj,P=p,class_logit=o['class_score'][0].cpu().numpy(),presence_logit=o['presence_score'][0].cpu().numpy())
                records.append({'id':r['id'],'image_sha256':r['image_sha256'],'predictions':pred,'all_connected_components':allboxes,
                    'class_logit':float(o['class_score'][0]),'presence_logit':float(o['presence_score'][0])})
                append(out/'journal.jsonl',{'event':'inference_completed','id':r['id'],'completed_images':len(records)})
                if dev.type=='cuda':memory()
        m.cpu();assert state_digest(m)==initial
        write(out/'predictions.json',records);write(out/'inference_receipt.json',{'status':'PASS','utc':utc(),'images':len(rows),
            'optimization_updates':0,'encoder':'PPCAM trained in this run; no Qwen','state_sha256_before_after':initial,
            'checkpoint_sha256':sha(out/'real_final.pt'),'F1_or_IoU_computed':False})
    except BaseException:
        write(out/'inference_failure.json',{'utc':utc(),'completed_images':len(records),'traceback':traceback.format_exc()});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--arm',required=True);a=p.parse_args();main(a.run,a.arm)
