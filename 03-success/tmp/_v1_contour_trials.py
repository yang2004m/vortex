from pathlib import Path
from PIL import Image,ImageDraw
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
import cv2,numpy as np

root=Path('qwen_region_contours_20261118')
im=Image.open(root/'V1.png').convert('RGB')
g=np.asarray(im.convert('L'),dtype=np.float32)
s=ndi.gaussian_filter(g,1.0)
b=ndi.gaussian_filter(s,13)
o=threshold_otsu(s)
items=[('raw',im),('current',Image.open(root/'V1_contours.png'))]
for ratio,contrast in [(1,4),(.85,8),(.8,14),(.7,20),(.55,27),(.72,10),(.72,16),(.82,22),(.92,25),(.98,32)]:
    mask=(s>=ratio*o)&(s-b>=contrast)
    curves,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    a=np.array(im)
    cv2.drawContours(a,[c for c in curves if cv2.contourArea(c)>=18],-1,(40,250,220),1)
    items.append((f'{ratio} / {contrast}',Image.fromarray(a)))
m=Image.new('RGB',(960,720),'#222222')
d=ImageDraw.Draw(m)
for i,(tag,pic) in enumerate(items):
    x=i%4*240;y=i//4*240
    d.text((x+7,y+3),tag,fill='white')
    m.paste(pic.resize((220,213)),(x+7,y+20))
m.save('tmp/v1_contour_trials.png')
print('otsu',o)
