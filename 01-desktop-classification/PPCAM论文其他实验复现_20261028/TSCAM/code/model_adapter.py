"""Unmodified author TS-CAM model; fresh initialization fixed before outcomes."""
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from vendor.tscam.deit import deit_tscam_small_patch16_224


def build_model():return deit_tscam_small_patch16_224(pretrained=False,num_classes=2)


class ManifestDataset(torch.utils.data.Dataset):
    def __init__(self,rows,training=False):
        self.rows=rows;ops=[transforms.Resize((224,224))]
        if training:ops += [transforms.RandomHorizontalFlip(.5),transforms.ColorJitter(.2,.2,.2,.05)]
        self.transform=transforms.Compose(ops+[transforms.ToTensor(),transforms.Normalize([.485,.456,.406],[.229,.224,.225])])

    def __len__(self):return len(self.rows)

    def __getitem__(self,i):
        r=self.rows[i]
        with Image.open(r['image_path']) as im:x=self.transform(im.convert('RGB'))
        return x,int(r['class_label']),r['source_id']


def logits_only(model,x):
    out=model(x)
    return out[0] if isinstance(out,tuple) else out


def loss_from_outputs(out,y,weights=None):
    logits=out[0] if isinstance(out,tuple) else out
    ce=torch.nn.functional.cross_entropy(logits,y,weight=weights)
    return ce,{'classification_CE':ce}


@torch.no_grad()
def four_maps(model,x,class_index=1):
    assert not model.training
    logits,cam=model(x)
    return logits,{'TSCAM':cam[:,class_index:class_index+1]},{}


def normalize_resize_and_boxes(array,width,height,threshold=.2):
    import cv2
    a=np.asarray(array,dtype=np.float32)
    assert a.ndim==2 and np.isfinite(a).all()
    a=cv2.resize(a,(width,height),interpolation=cv2.INTER_LINEAR);lo,hi=float(a.min()),float(a.max())
    norm=(a-lo)/(hi-lo) if hi>lo else np.zeros_like(a)
    n,_,stats,_=cv2.connectedComponentsWithStats((norm>threshold).astype(np.uint8),connectivity=8)
    boxes=[]
    for j in range(1,n):
        l,t,w,h,area=stats[j].tolist();boxes.append({'xyxy':[float(l),float(t),float(l+w),float(t+h)],'area_pixels':int(area)})
    return norm,boxes
