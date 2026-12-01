import copy,json,time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter
from skimage.filters import threshold_otsu
from skimage.measure import find_contours
from PIL import ImageDraw
from new_common import *
torch.set_num_threads(8);rows=dataset();torch.manual_seed(42)
ims=[];targets=[];known=[]
for r in rows:
    im=image(r['asset']).convert('L').resize((128,128));a=np.asarray(im,dtype=np.float32)/255
    a=np.clip((a-np.quantile(a,.02))/max(float(np.quantile(a,.98)-np.quantile(a,.02)),.01),0,1)
    smooth=gaussian_filter(a,.7);local=smooth-gaussian_filter(smooth,6);threshold=float(threshold_otsu(smooth))
    masks=np.stack([(smooth>threshold*k)&(local>-.015) for k in [.9,1.,1.1]])
    fg=masks.all(0);bg=~masks.any(0);ims.append(a);targets.append(fg.astype('float32'));known.append((fg|bg).astype('float32'))
x=torch.tensor(np.array(ims)[:,None],device='cuda');y=torch.tensor(np.array(targets)[:,None],device='cuda');mask=torch.tensor(np.array(known)[:,None],device='cuda')
tr=np.flatnonzero([r['split']=='train' for r in rows]);va=np.flatnonzero([r['split']=='val' for r in rows]);te=np.flatnonzero([r['split']=='test' for r in rows])
class PixelHead(nn.Module):
    def __init__(self):
        super().__init__();self.enc=nn.Sequential(nn.Conv2d(1,8,3,padding=1),nn.GELU(),nn.Conv2d(8,16,3,padding=1),nn.GELU());self.dec=nn.Sequential(nn.Conv2d(16,8,3,padding=1),nn.GELU(),nn.Conv2d(8,1,1))
    def forward(self,a):return self.dec(self.enc(a))
def metric(model,idx):
    probs=[];equiv=[]
    with torch.inference_mode():
        for start in range(0,len(idx),32):
            b=x[idx[start:start+32]];p=model(b).sigmoid();q=model(b.flip(-1)).sigmoid().flip(-1);probs.append(p.cpu().numpy());equiv.append(q.cpu().numpy())
    p=np.concatenate(probs)[:,0]>.5;q=np.concatenate(equiv)[:,0]>.5;t=np.array(targets)[idx]>.5;k=np.array(known)[idx]>.5
    iou=((p&t&k).sum((1,2))+1e-6)/(((p|t)&k).sum((1,2))+1e-6)
    eiou=((p&q).sum((1,2))+1e-6)/((p|q).sum((1,2))+1e-6)
    return {'pseudo_mask_iou':float(iou.mean()),'confident_pixel_accuracy':float((p[k]==t[k]).mean()),'predicted_foreground_fraction':float(p.mean()),'flip_equivariance_iou':float(eiou.mean())}
results=[];trained={}
for variant in ['pseudo_pixel','pseudo_pixel_equivariance','equivariance_only']:
    torch.manual_seed(42);rng=np.random.default_rng(42);model=PixelHead().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.002);best=-1;history=[]
    for epoch in range(20):
        order=rng.permutation(tr);losses=[];model.train()
        for start in range(0,len(order),32):
            ix=order[start:start+32];pred=model(x[ix]);prob=pred.sigmoid();loss=pred.sum()*0
            if variant!='equivariance_only':
                element=F.binary_cross_entropy_with_logits(pred,y[ix],reduction='none');fg=y[ix]*mask[ix];bg=(1-y[ix])*mask[ix]
                loss=.5*((element*fg).sum()/fg.sum().clamp_min(1)+(element*bg).sum()/bg.sum().clamp_min(1))
            if variant!='pseudo_pixel':loss=loss+F.mse_loss(model(x[ix].flip(-1)).sigmoid().flip(-1),prob)
            opt.zero_grad();loss.backward();opt.step();losses.append(float(loss.detach()))
        model.eval();v=metric(model,va)
        if v['pseudo_mask_iou']>best:best=v['pseudo_mask_iou'];state=copy.deepcopy(model.state_dict())
        history.append({'epoch':epoch+1,'loss':float(np.mean(losses)),'validation':v})
    model.load_state_dict(state);model.eval();trained[variant]=model
    results.append({'variant':variant,'validation_best_pseudo_iou':best,'test':metric(model,te),'history':history})
    torch.save(state,OUT/(variant+'.pt'));print('CONTOUR',variant,results[-1]['test'],flush=True)
save('probe3_training.json',{'train_regions':len(tr),'val_regions':len(va),'test_regions':len(te),'results':results,'limitations':['All contour accuracy measures use algorithmic weak masks, not independent manual outlines','No claim of true inner-bend retention or instance correctness','This validates the pixel-head stage; learned curve refinement is not implemented']})
selected=[]
for i in te:
    if any(ch in rows[i]['description'] for ch in '内外左右上下'):selected.append(i)
selected=selected[:96];assets=OUT/'contour_inputs';assets.mkdir(exist_ok=True)
def draw_lines(mask):
    canvas=Image.new('RGB',(128,128),'black');d=ImageDraw.Draw(canvas);curves=[]
    for curve in find_contours(mask.astype(float),.5):
        if len(curve)<10:continue
        xy=[(float(p[1]),float(p[0])) for p in curve];d.line(xy,fill='white',width=2);curves.append(xy)
    return canvas,curves
model=trained['pseudo_pixel_equivariance'];cases=[]
with torch.inference_mode():preds=model(x[selected]).sigmoid().cpu().numpy()[:,0]>.5
for n,i in enumerate(selected):
    r=rows[i];paths={'raw':r['asset']};orig=image(r['asset']).resize((128,128));raw=np.array(orig)
    weak=np.stack([targets[i],targets[i],targets[i]],-1)
    for name,msk in [('traditional',np.array(targets[i])>.5),('learned',preds[n]),('mismatched',preds[(n+1)%len(preds)])]:
        line,curves=draw_lines(msk);p=assets/f'{n:03d}_{name}.png';line.save(p);paths[name]=str(p)
        if name=='learned':
            overlay=np.maximum(raw,np.array(line));p2=assets/f'{n:03d}_overlay.png';Image.fromarray(overlay).save(p2);paths['overlay']=str(p2)
    cases.append(dict(r,views=paths,selection_note='first at most 96 date-held-out regions with direction words; not expert-verified relation pairs'))
save('relation_cases.json',cases)
