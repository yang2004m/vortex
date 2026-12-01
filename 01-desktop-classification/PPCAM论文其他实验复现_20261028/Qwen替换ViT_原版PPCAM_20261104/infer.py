import argparse,time,traceback
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image,ImageDraw
from common import ROOT,read,write,append,verify,sha,budget,state_digest,utc
from runtime import cuda,memory
from network import Model
from worker import encoder,images

def extract(raw,w,h,threshold=.2):
    a=cv2.resize(np.asarray(raw,np.float32),(w,h),interpolation=cv2.INTER_LINEAR)
    norm=(a-a.min())/(a.max()-a.min()) if a.max()>a.min() else np.zeros_like(a)
    _,_,stats,_=cv2.connectedComponentsWithStats((norm>threshold).astype(np.uint8),connectivity=8)
    boxes=[{'xyxy':[float(x),float(y),float(x+wi),float(y+he)],'area_pixels':int(area)} for x,y,wi,he,area in stats[1:]]
    boxes.sort(key=lambda r:-r['area_pixels']);return boxes[:1],norm,boxes

def overlay(image,heat):
    a=np.array(image.convert('RGB'));h,w=a.shape[:2];heat=cv2.resize(heat,(w,h),interpolation=cv2.INTER_LINEAR)
    color=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    return Image.fromarray(np.uint8(.55*a+.45*color))

def main(run):
    run=Path(run);out=run/'Qwen_PPCAM';c=read(ROOT/'config.json');verify(read(run/'source_binding.json'))
    tr=read(out/'training_receipt.json');assert tr['status']=='PASS' and not tr['fixture_only']
    dev=cuda();enc=encoder(dev,out/'inference_official_encoder.json');cp=torch.load(out/'final.pt',map_location='cpu',weights_only=False)
    assert cp['epoch']==c['epochs'];m=Model(c);m.load_state_dict(cp['model'],strict=True);del cp
    m.eval().requires_grad_(False);before=state_digest(m);assert before==tr['final_state_sha256'];m.to(dev)
    rows=read(ROOT/'data/targets.json');records=[];started=time.time()
    (out/'panels').mkdir(exist_ok=False);(out/'raw').mkdir(exist_ok=False)
    try:
        with torch.inference_mode():
            for r in rows:
                budget(run,started);assert sha(r['image'])==r['image_sha256']
                with Image.open(r['image']) as src:image=src.convert('RGB')
                rr={k:r[k] for k in ['id','image','image_sha256']};rr.update(label=0,split='inference')
                f=enc.encode(images([rr],False),448).float();z,maps=m.maps(f)
                raw={k:a[0].cpu().numpy() for k,a in maps.items()};assert all(np.isfinite(a).all() for a in raw.values())
                w,h=image.size;boxes,heat,allboxes=extract(raw['R'],w,h,c['heatmap_threshold'])
                boxed=image.copy();hm=overlay(image,heat)
                for pic in [boxed,hm]:
                    d=ImageDraw.Draw(pic)
                    for b in boxes:d.rectangle(tuple(b['xyxy']),outline=(255,170,0),width=3)
                boxed.save(out/'panels'/(r['id']+'_box.jpg'),quality=92);hm.save(out/'panels'/(r['id']+'_heat.jpg'),quality=92)
                for k in ['P','S']:
                    _,a,_=extract(raw[k],w,h,c['heatmap_threshold']);overlay(image,a).save(out/'panels'/(r['id']+'_'+k+'.jpg'),quality=92)
                np.savez_compressed(out/'raw'/(r['id']+'.npz'),**raw,logits=z[0].cpu().numpy())
                records.append({'id':r['id'],'image_sha256':r['image_sha256'],'predictions':boxes,'all_connected_components':allboxes,'classification_logits':z[0].cpu().tolist()})
                append(out/'journal.jsonl',{'event':'inference_completed','id':r['id'],'completed_images':len(records)});memory()
        m.cpu();assert state_digest(m)==before
        write(out/'predictions.json',records);write(out/'inference_receipt.json',{'status':'PASS','utc':utc(),'target_images':len(records),
            'official_encoder_images':len(records),'task_head_images':len(records),'optimization_updates':0,'model_state_sha256_before_after':before,
            'checkpoint_sha256':sha(out/'final.pt'),'F1_IoU_computed':False})
    except BaseException:
        write(out/'inference_failure.json',{'utc':utc(),'completed_images':len(records),'traceback':traceback.format_exc()});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args();main(a.run)
