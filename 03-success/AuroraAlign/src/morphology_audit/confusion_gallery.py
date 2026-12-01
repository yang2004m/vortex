"""Post-hoc review pairing by model-observed similarity, never a training miner."""
import json,csv
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/morphology_audit_20261113'
def similarity(a,b):
 x=set(a['morphology_labels']);y=set(b['morphology_labels']);j=len(x&y)/len(x|y)
 f=sum(a['features'][k]==b['features'][k]and a['features'][k]!='unknown'for k in a['features'])/len(a['features'])
 return .5*j+.3*(a['winding_evidence']==b['winding_evidence'])+.2*f
def main():
 ann=[json.loads(s)for s in(OUT/'morphology_annotations.jsonl').read_text(encoding='utf-8').splitlines()];a=[x for x in ann if x['source_origin']=='provided_box'];b=[x for x in ann if x['source_origin']=='generated_proposal'];index={x['region_id']:x for x in ann};pairs=[]
 detailed=[x for x in b if any(t in x['morphology_labels']for t in ['spiral','curl','hook','bend','fold','crossing'])and x['contrast']!='low'];b=detailed or b
 for x in a:
  s,y=max(((similarity(x,y),y)for y in b),key=lambda v:(v[0],v[1]['region_id']))
  pairs.append(dict(provided_region_id=x['region_id'],proposal_region_id=y['region_id'],observation_similarity=s,provided_labels=';'.join(x['morphology_labels']),proposal_labels=';'.join(y['morphology_labels']),provided_winding=x['winding_evidence'],proposal_winding=y['winding_evidence'],selection_note='Similar automatic morphology across source groups; source provenance is NOT local morphology truth'))
 pairs.sort(key=lambda r:(-r['observation_similarity'],r['provided_region_id']))
 with(OUT/'confusable_source_pairs.csv').open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
 chosen=[];used=set()
 for p in pairs:
  if not any(t in index[p['provided_region_id']]['morphology_labels']for t in ['spiral','curl','hook','bend','fold','crossing']):continue
  if p['proposal_region_id']in used:continue
  used.add(p['proposal_region_id']);chosen.append(p)
  if len(chosen)==20:break
 for page in range((len(chosen)+4)//5):
  canvas=Image.new('RGB',(1120,5*240),'#eeeeee');draw=ImageDraw.Draw(canvas)
  for row,pair in enumerate(chosen[page*5:(page+1)*5]):
   x=index[pair['provided_region_id']];y=index[pair['proposal_region_id']]
   for col,(item,key)in enumerate([(x,'target_path'),(x,'context_path'),(y,'target_path'),(y,'context_path')]):
    with Image.open(item[key])as im:t=ImageOps.contain(im.convert('RGB'),(260,180));canvas.paste(t,(col*280,row*240))
   draw.text((4,row*240+185),'Provided box: '+x['region_id']+' '+','.join(x['morphology_labels']),fill='black');draw.text((565,row*240+185),'Proposal: '+y['region_id']+' '+','.join(y['morphology_labels']),fill='black');draw.text((4,row*240+210),'Source groups only; both local morphologies remain unverified. score='+str(round(pair['observation_similarity'],3)),fill='black')
  canvas.save(OUT/'morphology_contact_sheets'/f'confusable_pairs_{page+1:02d}.jpg')
 print('Paired',len(a),'provided regions for post-hoc review; visualized',len(chosen),'distinct source pairs.')
if __name__=='__main__':main()
