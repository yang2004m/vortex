import json,csv,hashlib,math,collections
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
R=Path(__file__).parent
DATA=Path(r'/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/data/真实图片与人工框_150张_20261111')
records=json.loads((DATA/'annotations.json').read_text(encoding='utf-8-sig'))['images'];rows=[];coco={'images':[],'annotations':[],'categories':[{'id':1,'name':'human_confirmed_target_unspecified_morphology'}]};thumbs=[]
for i,x in enumerate(records):
 p=(DATA/x['image']).resolve();assert p.is_relative_to(DATA.resolve())
 errs=[];sha=hashlib.sha256(p.read_bytes()).hexdigest()
 if sha!=x['image_sha256']:errs.append('image_sha_mismatch')
 a=(DATA/x['original_annotation']).resolve()
 if not a.is_relative_to(DATA.resolve()):raise ValueError('annotation path escapes dataset')
 if hashlib.sha256(a.read_bytes()).hexdigest()!=x['annotation_sha256']:errs.append('annotation_sha_mismatch')
 with Image.open(p)as im:
  im.load();w,h=im.size
  if(w,h)!=(x['width'],x['height']):errs.append('dimension_mismatch')
  b=x['box_xyxy'];valid=len(b)==4 and all(math.isfinite(v)for v in b)and 0<=b[0]<b[2]<=w and 0<=b[1]<b[3]<=h
  if not valid:errs.append('invalid_box')
  if valid:
   l,t,r,bt=b;bw=r-l;bh=bt-t;crop=[math.floor(l),math.floor(t),math.ceil(r),math.ceil(bt)];context=[max(0,math.floor(l-.5*bw)),max(0,math.floor(t-.5*bh)),min(w,math.ceil(r+.5*bw)),min(h,math.ceil(bt+.5*bh))]
   for dirname,cb in [('target_crops',crop),('context_crops',context)]:
    (R/dirname).mkdir(exist_ok=True);im.crop(cb).save(R/dirname/(x['image_id']+'.png'))
   if i in [0,9,19,29,49,74,99,109,119,129,139,149]:
    thumb=im.convert('RGB');ImageDraw.Draw(thumb).rectangle(b,outline='red',width=2);thumb=ImageOps.contain(thumb,(220,220));canvas=Image.new('RGB',(240,250),'white');canvas.paste(thumb,((240-thumb.width)//2,0));ImageDraw.Draw(canvas).text((4,225),x['image_id'],fill='black');thumbs.append(canvas)
   coco['images'].append({'id':i+1,'file_name':str(p),'width':w,'height':h,'source_image_id':x['image_id'],'annotation_complete':x.get('annotation_complete'),'morphology_label':x.get('morphology_label')})
   coco['annotations'].append({'id':i+1,'image_id':i+1,'category_id':1,'bbox':[l,t,bw,bh],'area':bw*bh,'iscrowd':0,'human_confirmed':x['human_confirmed'],'exhaustive_ground_truth':False})
  rows.append(dict(image_id=x['image_id'],batch=x['batch'],image=str(p),image_sha256=sha,width=w,height=h,box_xyxy=json.dumps(b),box_valid=valid,checks_pass=not errs,errors=';'.join(errs),human_confirmed=x['human_confirmed'],morphology_label=x.get('morphology_label'),annotation_complete=x.get('annotation_complete'),negative_status='unknown',background_is_negative=False,target_crop='target_crops/'+x['image_id']+'.png'if valid else '',context_crop='context_crops/'+x['image_id']+'.png'if valid else '',event_group='unresolved',split='unassigned',reviewer_morphology='',reviewer_geometry='',reviewer_box_extent='',reviewer_negative_status='unknown',reviewer_name=''))
with(R/'image_annotation_audit.csv').open('w',encoding='utf-8-sig',newline='')as f:
 wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
counts=collections.Counter(x['image_sha256']for x in rows)
stats=dict(images=len(rows),batch_counts=dict(collections.Counter(x['batch']for x in rows)),valid_boxes=sum(x['box_valid']for x in rows),all_checks_pass=sum(x['checks_pass']for x in rows),unique_image_hashes=len(counts),duplicate_image_records=sum(v-1 for v in counts.values()),human_confirmed=sum(x['human_confirmed']for x in rows),morphology_labels_available=sum(x['morphology_label']is not None for x in rows),annotation_completeness_known=sum(x['annotation_complete']is not None for x in rows),negative_images_confirmed=0,model_experiment_run=False)
(R/'image_audit_stats.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf-8');(R/'targets_coco_partial.json').write_text(json.dumps(coco,ensure_ascii=False,indent=2),encoding='utf-8')
sheet=Image.new('RGB',(240*4,250*3),'white')
for i,t in enumerate(thumbs):sheet.paste(t,((i%4)*240,(i//4)*250))
sheet.save(R/'annotation_contact_sheet.jpg')
print(json.dumps(stats,ensure_ascii=False))
