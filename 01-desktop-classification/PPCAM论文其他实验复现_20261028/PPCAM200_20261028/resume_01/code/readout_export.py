"""Single forward exports original maps and fixed soft contrast readout."""
import numpy as np
import torch
from PIL import Image,ImageDraw
from common import ROOT,read_csv,sha,write_json,event
from model_adapter import ManifestDataset,four_maps,normalize_resize_and_boxes

@torch.no_grad()
def export_maps(model,tag,checkpoint_sha):
 model.eval();out=ROOT/'results'/('maps_'+tag);out.mkdir(exist_ok=False);records=[]
 for row in read_csv(ROOT/'data/localization_inputs.csv'):
  assert sha(row['image_path'])==row['image_sha256'];x,_,_=ManifestDataset([row])[0];capture={}
  def grab(mod,inp,value):capture['signed']=value.detach()
  handle=model.head.register_forward_hook(grab)
  try:logits,maps,parts=four_maps(model,x[None].cuda(),class_index=1)
  finally:handle.remove()
  signed=capture['signed'];d=signed[:,1:2]-signed[:,0:1];soft=maps['M2_PSA']*(.5+.5*torch.sigmoid(d))
  assert (soft>=.5*maps['M2_PSA']).all() and (soft<=maps['M2_PSA']).all()
  maps['C4_soft_contrast']=soft
  arrays={k:v[0,0].cpu().numpy() for k,v in maps.items()}
  np.savez_compressed(out/(row['source_id']+'.npz'),**arrays,S0_signed=signed[0,0].cpu().numpy(),S1_signed=signed[0,1].cpu().numpy(),D=d[0,0].cpu().numpy())
  original=Image.open(row['image_path']).convert('RGB');plate=Image.new('RGB',(1800,325),'white');draw=ImageDraw.Draw(plate);plate.paste(original.resize((300,300)),(0,25));draw.text((4,5),row['source_id']+' original',fill='black')
  case={'source_id':row['source_id'],'image_path':row['image_path'],'image_sha256':row['image_sha256'],'checkpoint_sha256':checkpoint_sha,'map_class_index':1,'width':original.width,'height':original.height,'logits':logits[0].cpu().tolist(),'maps':{}}
  for col,(key,array) in enumerate(arrays.items(),1):
   norm,boxes=normalize_resize_and_boxes(array,original.width,original.height)
   case['maps'][key]={'boxes_xyxy':boxes,'threshold':.2,'min_area':1,'coordinate_convention':'original_image_xyxy_right_bottom_exclusive'}
   rgb=np.array(original,dtype=np.float32);rgb[:,:,0]=.65*rgb[:,:,0]+.35*norm*255;rgb[:,:,1:]*=.8
   view=Image.fromarray(np.clip(rgb,0,255).astype('uint8'));p=ImageDraw.Draw(view)
   for box in boxes:p.rectangle(box['xyxy'],outline='lime',width=2)
   plate.paste(view.resize((300,300)),(col*300,25));draw.text((col*300+3,5),key,fill='black')
  panel=out/(row['source_id']+'.jpg');plate.save(panel,quality=92);case['panel']=str(panel.relative_to(ROOT));records.append(case)
  event('localization_export_case',tag=tag,source_id=row['source_id'],optimizer_updates=0)
 write_json(out/'predictions.json',records);return len(records)
