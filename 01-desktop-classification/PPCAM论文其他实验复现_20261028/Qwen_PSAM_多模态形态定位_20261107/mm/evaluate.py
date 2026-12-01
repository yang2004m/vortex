from pathlib import Path
import contextlib,shutil
import numpy as np,torch
from .common import write,sha,utc,state_sha
from .metrics import first_valid,summarize

def autocast(device,precision):return torch.autocast('cuda',dtype=torch.bfloat16) if device.type=='cuda' and precision=='bf16' else contextlib.nullcontext()

@torch.inference_mode()
def evaluate(model,bank,ids,c,counts,category='validation',export=None,run=None):
    model.eval();rows=[];export=Path(export) if export else None
    if export:export.mkdir(exist_ok=False);(export/'raw').mkdir();(export/'heat').mkdir()
    for start in range(0,len(ids),c['validation_batch']):
        ii=ids[start:start+c['validation_batch']];f,_=bank.batch(ii);counts[category+'_head_started']+=len(ii)
        with autocast(bank.device,c['precision']):o=model(f)
        assert all(torch.isfinite(o[k]).all() for k in ['objectness','boxes','class_score','P'])
        predictions,bb=first_valid(o,c);counts[category+'_head_completed']+=len(ii)
        for j,ix in enumerate(ii):
            r=bank.rows[int(ix)];key=r['domain']+'_'+r['id'];logit=float(o['class_score'][j]);label=int(r['label'])
            rec=dict(key=key,id=r['id'],domain=r['domain'],split=r['split'],image=r['image'],image_sha256=r['image_sha256'],label=label,
                classification_logit=logit,classification_probability=float(o['class_score'][j].float().sigmoid()),classification_prediction=int(logit>=0),predictions=predictions[j])
            if r['domain']=='synthetic':rec['ground_truth_normalized']=(np.asarray(r['boxes'],float)/440).tolist()
            if export:
                from PIL import Image,ImageDraw
                path=bank.root/r['image'];assert sha(path)==r['image_sha256']
                with Image.open(path) as im:im=im.convert('RGB');w,h=im.size;original=np.asarray(im)
                rec.update(image_width=w,image_height=h)
                for p in rec['predictions']:p['xyxy']=[p['xyxy_normalized'][i]*(w if i%2==0 else h) for i in range(4)]
                image_dir=Path(run)/'images';image_dir.mkdir(exist_ok=True);dest=image_dir/(r['image_sha256']+path.suffix)
                if not dest.exists():shutil.copyfile(path,dest)
                rec['image_rel']=str(dest.relative_to(run)).replace('\\','/')
                arrays=dict(objectness=o['objectness'][j,0].float().cpu().numpy(),P=o['P'][j].float().cpu().numpy(),boxes_normalized_xyxy=bb[j].cpu().numpy(),classification_logit=np.asarray(logit))
                if 'morphology_logits' in o:
                    arrays.update(morphology_logits=o['morphology_logits'][j].float().cpu().numpy(),attribute_logits=o['attribute_logits'][j].float().cpu().numpy(),beta=np.asarray(float(o['beta'])))
                np.savez_compressed(export/'raw'/f'{key}.npz',**arrays)
                # Fixed absolute color scale, never per-image min/max.
                for field,values in [('objectness',arrays['objectness']),('P',arrays['P'])]:
                    a=np.asarray(Image.fromarray(values.astype(np.float32),'F').resize((w,h),Image.Resampling.BILINEAR)).clip(0,1)
                    rgb=np.stack([a,1-np.abs(2*a-1),1-a],-1)*255
                    overlay=Image.fromarray((.65*original+.35*rgb).clip(0,255).astype(np.uint8));draw=ImageDraw.Draw(overlay)
                    for p in rec['predictions']:draw.rectangle(p['xyxy'],outline=(255,55,40),width=max(1,w//220))
                    out=export/'heat'/f'{key}_{field}.jpg';overlay.save(out,quality=90)
                    rec[field+'_heat']=str(out.relative_to(run)).replace('\\','/')
            rows.append(rec)
    synthetic=bool(rows) and all(r['domain']=='synthetic' for r in rows)
    stats=summarize(rows,synthetic)
    if export:
        write(export/'predictions.json',rows);write(export/'inference_receipt.json',dict(status='PASS',utc=utc(),images=len(rows),optimizer_updates=0,head_forwards=len(rows),
              decoder='threshold 0.3, stable descending first-valid, normalized xyxy clipped then mapped to original dimensions',statistics=stats,
              real_localization_metrics=False,model_state_sha256=state_sha(model)))
    return stats
