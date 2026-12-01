from pathlib import Path
import numpy as np,torch
from PIL import Image
from common import ROOT,write,utc,state_digest
from model import boxes,valid_grid

@torch.inference_mode()
def infer(m,bank,out,c):
    out=Path(out);out.mkdir(exist_ok=False);(out/'heat').mkdir();(out/'raw').mkdir()
    m.eval();before=state_digest(m);rows=[r for r in bank.rows if r['domain']=='target' or r['domain']=='real' and r['split']=='test_unboxed']
    valid=valid_grid(bank.device);results=[]
    for start in range(0,len(rows),16):
        rr=rows[start:start+16];f,_=bank.batch([r['index'] for r in rr]);o=m(f);bb=boxes(o['boxes'],c).reshape(len(rr),196,4).clamp(0,1)
        obj=o['objectness'].sigmoid()[:,0];scores=obj.flatten(1).masked_fill(~valid[None],-1)
        for i,r in enumerate(rr):
            sc,order=torch.sort(scores[i],descending=True,stable=True);pred=[]
            for value,idx in zip(sc.cpu().tolist(),order.cpu().tolist()):
                if value<c['threshold']:break
                b=bb[i,idx].cpu().numpy()*440
                if b[2]>b[0] and b[3]>b[1]:pred=[dict(xyxy=b.tolist(),score=value,grid_index=idx)];break
            key=r['domain']+'_'+r['id'];a=obj[i].cpu().numpy();pattern=o['P'][i].cpu().numpy()
            np.savez_compressed(out/'raw'/(key+'.npz'),objectness=a,P=pattern,boxes_normalized_xyxy=bb[i].cpu().numpy(),classification_logit=o['class_score'][i].cpu().numpy())
            heat=np.asarray(Image.fromarray(np.uint8(np.clip(a*valid.reshape(14,14).cpu().numpy(),0,1)*255)).resize((440,440),Image.Resampling.BILINEAR))
            # Fixed absolute 0..1 palette; no per-image minmax changes the output score.
            import cv2
            rgb=cv2.cvtColor(cv2.applyColorMap(heat,cv2.COLORMAP_TURBO),cv2.COLOR_BGR2RGB)
            with Image.open(ROOT/r['image']) as im:original=np.asarray(im.convert('RGB'))
            Image.fromarray(np.uint8(.55*original+.45*rgb)).save(out/'heat'/(key+'.jpg'),quality=90)
            results.append(dict(key=key,id=r['id'],domain=r['domain'],image=r['image'],image_sha256=r['image_sha256'],
                frame_name_training_overlap=r.get('frame_name_training_overlap',False),predictions=pred,
                classification_logit=float(o['class_score'][i]),heat='heat/'+key+'.jpg'))
    assert state_digest(m)==before
    write(out/'predictions.json',results);write(out/'inference_receipt.json',dict(status='PASS',utc=utc(),images=len(rows),
          new_task_forwards=len(rows),new_encoder_forwards=0,optimizer_updates=0,real_F1_IoU_computed=False,state_sha256_before_after=before))
