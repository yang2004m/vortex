"""All target images, single box and native localization heatmaps; no F1."""
import argparse, csv, json, shutil, time, traceback
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image,ImageDraw
from common import ROOT,read,write,append,sha,verify,budget,state_digest,utc
from runtime import cuda,memory

def normalize(a):
    a=np.asarray(a,dtype=np.float32);assert np.isfinite(a).all()
    return (a-a.min())/(a.max()-a.min()) if a.max()>a.min() else np.zeros_like(a)

def ppcam_box(raw,w,h,threshold):
    a=normalize(cv2.resize(raw,(w,h),interpolation=cv2.INTER_LINEAR))
    n,_,stats,_=cv2.connectedComponentsWithStats((a>threshold).astype(np.uint8),connectivity=8)
    candidates=[]
    for left,top,wi,he,area in stats[1:]:
        candidates.append({'xyxy':[float(left),float(top),float(left+wi),float(top+he)],'area_pixels':int(area)})
    candidates.sort(key=lambda r:-r['area_pixels'])
    return candidates[:1],a,candidates

def qwen_box(obj,boxes,w,h,threshold):
    from network import valid_grid
    valid=valid_grid('cpu').numpy().reshape(14,14);s=np.where(valid,obj,-1)
    # Rank by score with stable grid-index ties; skip degenerate clipped boxes.
    order=np.lexsort((np.arange(196),-s.reshape(-1)))
    for k in order:
        score=float(s.flat[k])
        if score<threshold:return []
        xy=np.clip(boxes.reshape(-1,4)[k],0,1)*np.array([w,h,w,h])
        if xy[2]>xy[0] and xy[3]>xy[1]:
            return [{'xyxy':xy.tolist(),'score':score,'grid_index':int(k)}]
    return []

def panel_files(out,r,image,heat,boxes,pattern=None):
    folder=out/'panels';folder.mkdir(exist_ok=True)
    a=np.array(image.convert('RGB'));h,w=a.shape[:2]
    if heat.shape!=(h,w):heat=cv2.resize(heat,(w,h),interpolation=cv2.INTER_LINEAR)
    color=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(heat,0,1)*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
    overlay=Image.fromarray(np.uint8(.55*a+.45*color));boxed=Image.fromarray(a)
    for im in [overlay,boxed]:
        draw=ImageDraw.Draw(im)
        for b in boxes:draw.rectangle(tuple(b['xyxy']),outline=(255,170,0),width=3)
    boxed.save(folder/(r['id']+'_box.jpg'),quality=92);overlay.save(folder/(r['id']+'_heat.jpg'),quality=92)
    if pattern is not None:
        p=cv2.resize(pattern,(w,h),interpolation=cv2.INTER_LINEAR)
        color=cv2.cvtColor(cv2.applyColorMap(np.uint8(np.clip(p,0,1)*255),cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
        Image.fromarray(np.uint8(.55*a+.45*color)).save(folder/(r['id']+'_pattern.jpg'),quality=92)

def main(run,arm):
    run=Path(run);out=run/arm;c=read(ROOT/'config.json');verify(read(run/'source_binding.json'))
    assert read(out/'training_receipt.json')['status']=='PASS'
    assert not (out/'predictions.json').exists(),'Do not duplicate inference'
    dev=cuda();qwen=arm=='B_Qwen_PSAM';counts={'target_forwards':0,'official_encoder_forwards':0,'frozen_cache_reads':0,'optimization_updates':0}
    cp=torch.load(out/'real_final.pt',map_location='cpu',weights_only=False)
    assert cp['phase']=='real' and cp['epoch']==c['real_epochs']
    if qwen:
        from network import Model,valid_grid
        from geometry import dense_boxes_v1
        from worker import Features
        from vendor.models import QwenEncoder
        m=Model('residual_psam',c);ld=Features();enc=None
        lookup={r['image_sha256']:r for r in read(ROOT/'data/real.json')+read(ROOT/'data/synthetic.json')}
    else:
        from stable_api import model,transforms,native_maps
        m=model();tf=transforms(False)
    m.load_state_dict(cp['model'],strict=True);del cp;m.eval().requires_grad_(False);before=state_digest(m);m.to(dev)
    assert before==read(out/'training_receipt.json')['final_state_sha256']
    rows=read(ROOT/'data/targets.json');records=[];started=time.time();rawdir=out/'raw';rawdir.mkdir(exist_ok=False)
    try:
        with torch.inference_mode():
            for r in rows:
                budget(run,started);assert sha(r['image'])==r['image_sha256']
                with Image.open(r['image']) as im:image=im.convert('RGB')
                w,h=image.size
                if qwen:
                    cached=lookup.get(r['image_sha256'])
                    if cached:
                        f=ld([cached],dev);counts['frozen_cache_reads']+=1
                    else:
                        if enc is None:
                            enc=QwenEncoder(c['qwen_official_model'],dev)
                            ref=read(ROOT/'data/official_encoder.json')
                            assert enc.receipt['loaded_vision_tensor_sha256']==ref['loaded_vision_tensor_sha256']
                            assert enc.receipt['preprocessor_sha256']==ref['preprocessor_sha256']
                            write(out/'official_encoder_receipt.json',enc.receipt)
                        f=enc.encode([image],448).half().float();counts['official_encoder_forwards']+=1
                    o=m(f);obj=o['objectness'].sigmoid()[0,0].cpu().numpy();b=dense_boxes_v1(o['boxes'])[0].cpu().numpy()
                    pattern=o['P'][0].cpu().numpy();pred=qwen_box(obj,b,w,h,c['qwen_threshold'])
                    heat=obj*valid_grid('cpu').numpy().reshape(14,14)
                    raw={'objectness':obj,'P':pattern,'boxes_normalized_xyxy':b,'classification_logit':o['class_score'][0].cpu().numpy()}
                    label={'classification_logit':float(o['class_score'][0]),'maximum_valid_objectness':float(heat.max())}
                else:
                    logits,cams=native_maps(m,tf(image)[None].to(dev));a=cams[0].cpu().numpy()
                    pred,heat,allboxes=ppcam_box(a,w,h,c['ppcam_threshold']);pattern=None
                    raw={'native_PPCAM_class1':a,'classification_logits':logits[0].cpu().numpy()}
                    label={'classification_logits':logits[0].cpu().tolist(),'all_connected_components':allboxes}
                assert all(np.isfinite(v).all() for v in raw.values())
                np.savez_compressed(rawdir/(r['id']+'.npz'),**raw)
                panel_files(out,r,image,heat,pred,pattern)
                records.append({'id':r['id'],'image_sha256':r['image_sha256'],'predictions':pred,**label})
                counts['target_forwards']+=1;memory()
                append(out/'journal.jsonl',{'event':'target_inference_completed','id':r['id'],'counts':counts.copy()})
        m.cpu();assert state_digest(m)==before
        write(out/'predictions.json',records);write(out/'inference_receipt.json',{'status':'PASS','utc':utc(),'counts':counts,
            'model_state_sha256_before_after':before,'fixed_final_checkpoint_sha256':sha(out/'real_final.pt'),
            'localization_f1_computed':False,'heatmap':'native code_stable positive-class CAM, per-image minmax' if not qwen else 'absolute sigmoid objectness; P available as auxiliary'})
    except BaseException:
        write(out/'inference_failure.json',{'utc':utc(),'counts':counts,'traceback':traceback.format_exc()});raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--arm',required=True);a=p.parse_args();main(a.run,a.arm)
