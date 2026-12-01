"""Pinned author B-CAM architecture and four loss terms, with explicit local protocol."""
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from vendor.wsol.resnet import resnet50


def build_model():
    return resnet50('bcam',pretrained=False,num_classes=2,large_feature_map=True,num_head=60,acol_drop_threshold=.7)


class ManifestDataset(torch.utils.data.Dataset):
    def __init__(self,rows,training=False):
        self.rows=rows
        ops=[transforms.Resize((224,224))]
        if training:ops += [transforms.RandomHorizontalFlip(.5),transforms.ColorJitter(.2,.2,.2,.05)]
        self.transform=transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

    def __len__(self):return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r['image_path']) as im:x=self.transform(im.convert('RGB'))
        return x,int(r['class_label']),r['source_id']


def loss_from_outputs(out,y,weights=None):
    f=torch.nn.functional
    onehot=f.one_hot(y,num_classes=2).to(out['logits'].dtype)
    parts={'loss_ff':f.cross_entropy(out['logits'],y,weight=weights),
           'loss_fb':f.multilabel_soft_margin_loss(out['logits_rev'],1-onehot),
           'loss_bf':f.multilabel_soft_margin_loss(out['logits_back'],torch.ones_like(onehot)),
           'loss_bb':f.multilabel_soft_margin_loss(out['logits_back_rev'],torch.zeros_like(onehot))}
    return parts['loss_ff']+.3*parts['loss_fb']+.3*parts['loss_bf']+.2*parts['loss_bb'],parts


def logits_only(model,x):return model(x)['logits']


@torch.no_grad()
def four_maps(model,x,class_index=1):
    assert not model.training
    labels=torch.full((x.shape[0],),class_index,dtype=torch.long,device=x.device)
    out=model(x,labels=labels,return_cam=True)
    logits,_,_,_,_,fore,back=out
    a=fore[:,class_index:class_index+1];b=back[:,class_index:class_index+1]
    mask=(a>b).to(torch.uint8)
    return logits,{'BCAM_object_score':a,'BCAM_background_score':b,'BCAM_binary_mask':mask},{}


def normalize_resize_and_boxes(array,width,height,threshold=.2):
    import cv2
    raw=np.asarray(array)
    assert raw.ndim==2 and np.isfinite(raw).all()
    if raw.dtype==np.uint8:
        norm=cv2.resize(raw,(width,height),interpolation=cv2.INTER_NEAREST).astype(np.float32)
    else:
        a=cv2.resize(raw.astype(np.float32),(width,height),interpolation=cv2.INTER_LINEAR)
        lo,hi=float(a.min()),float(a.max())
        norm=(a-lo)/(hi-lo) if hi>lo else np.zeros_like(a)
    n,_,stats,_=cv2.connectedComponentsWithStats((norm>threshold).astype(np.uint8),connectivity=8)
    boxes=[]
    for j in range(1,n):
        l,t,w,h,area=stats[j].tolist()
        boxes.append({'xyxy':[float(l),float(t),float(l+w),float(t+h)],'area_pixels':int(area)})
    return norm,boxes
