"""Declared dimension-corrected author CATR; keep all four training objectives."""
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from vendor.catr.models import CATR_cub
from functools import partial


class CATRForRun(CATR_cub):
    def forward(self,x):
        out=super().forward(x)
        if self.training:return {'logits':out[0],'attention_logits':out[1],'author_model':self}
        return out


def build_model():
    m=CATRForRun(img_size=224,patch_size=16,in_chans=3,num_classes=2,embed_dim=384,depth=12,num_heads=6,
                 mlp_ratio=4,qkv_bias=True,norm_layer=partial(torch.nn.LayerNorm,eps=1e-6))
    m.loss=torch.nn.CrossEntropyLoss(weight=torch.tensor([5475/(2*2382),5475/(2*3093)],dtype=torch.float32))
    return m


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


def loss_from_outputs(out,y,weights=None):
    loss,awl,parts=out['author_model'].get_loss(out['logits'],out['attention_logits'],y)
    return loss,dict(zip(['loss_x','loss_csm','loss_ocm_sparse','loss_ocm_alignment'],parts))


def logits_only(model,x):
    out=model(x)
    return out['logits'] if isinstance(out,dict) else out[0]


@torch.no_grad()
def four_maps(model,x,class_index=1):
    assert not model.training
    out=model(x)
    return out[0],{'CATR':out[1][:,class_index:class_index+1],'CATR_OCM_map':out[4]},{}


def normalize_resize_and_boxes(array,width,height,threshold=.2):
    import cv2
    a=np.asarray(array,dtype=np.float32);assert a.ndim==2 and np.isfinite(a).all()
    a=cv2.resize(a,(width,height),interpolation=cv2.INTER_LINEAR);lo,hi=float(a.min()),float(a.max())
    norm=(a-lo)/(hi-lo) if hi>lo else np.zeros_like(a)
    n,_,stats,_=cv2.connectedComponentsWithStats((norm>threshold).astype(np.uint8),connectivity=8)
    boxes=[]
    for j in range(1,n):
        l,t,w,h,area=stats[j].tolist();boxes.append({'xyxy':[float(l),float(t),float(l+w),float(t+h)],'area_pixels':int(area)})
    return norm,boxes
