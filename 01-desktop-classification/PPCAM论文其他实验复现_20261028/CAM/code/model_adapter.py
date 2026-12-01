"""Canonical CAM reconstruction. Historical custom forward source is missing."""
import torch
import numpy as np
from torchvision import models,transforms
from PIL import Image


class ResNetCAM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        body=models.resnet18(weights=None)
        self.features=torch.nn.Sequential(*list(body.children())[:-2])
        self.cam_conv=torch.nn.Conv2d(512,2,1,bias=False)
        self.avgpool=torch.nn.AdaptiveAvgPool2d(1)

    def forward(self,x):
        return self.avgpool(self.cam_conv(self.features(x))).flatten(1)


def build_model():return ResNetCAM()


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


def logits_only(model,x):return model(x)


@torch.no_grad()
def four_maps(model,x,class_index=1):
    assert not model.training
    feat=model.features(x)
    cam=model.cam_conv(feat)
    return model.avgpool(cam).flatten(1),{'CAM':cam[:,class_index:class_index+1]}, {'features':feat}


def normalize_resize_and_boxes(array,width,height,threshold=.2):
    import cv2
    a=np.asarray(array,dtype=np.float32)
    assert a.ndim==2 and np.isfinite(a).all()
    a=cv2.resize(a,(width,height),interpolation=cv2.INTER_LINEAR)
    low,high=float(a.min()),float(a.max())
    norm=(a-low)/(high-low) if high>low else np.zeros_like(a)
    n,_,stats,_=cv2.connectedComponentsWithStats((norm>threshold).astype(np.uint8),connectivity=8)
    boxes=[]
    for j in range(1,n):
        l,t,w,h,area=stats[j].tolist()
        boxes.append({'xyxy':[float(l),float(t),float(l+w),float(t+h)],'area_pixels':int(area)})
    return norm,boxes
