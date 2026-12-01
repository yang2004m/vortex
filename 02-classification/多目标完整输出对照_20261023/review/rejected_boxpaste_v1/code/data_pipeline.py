from common import *

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def array_sha(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def overlap(a,b,margin=0):return min(a[2]+margin,b[2])>max(a[0]-margin,b[0]) and min(a[3]+margin,b[3])>max(a[1]-margin,b[1])

def eligible_sources(records):
 out=[]
 for r in records:
  for j,b in enumerate(r['boxes']):
   m=max(P['treatment']['patch_context_min_pixels'],int(math.ceil(max(b[2]-b[0],b[3]-b[1])*P['treatment']['patch_context_fraction'])))
   crop=[max(0,math.floor(b[0])-m),max(0,math.floor(b[1])-m),min(r['width'],math.ceil(b[2])+m),min(r['height'],math.ceil(b[3])+m)]
   if not any(overlap(crop,v) for k,v in enumerate(r['boxes']) if j!=k):out.append((r,j,crop))
 assert out;return out

def render(recipe,byid,verify=True):
 anchor=byid[recipe['anchor_id']];donor=byid[recipe['donor_id']]
 if verify:assert sha(anchor['path'])==anchor['sha256'] and sha(donor['path'])==donor['sha256']
 base=np.array(Image.open(anchor['path']).convert('RGB'));source=np.array(Image.open(donor['path']).convert('RGB'));x0,y0,x1,y1=recipe['source_crop'];px,py,qx,qy=recipe['paste_rect'];patch=source[y0:y1,x0:x1].copy();h,w=patch.shape[:2];assert (qx-px,qy-py)==(w,h)
 b=donor['boxes'][recipe['donor_gt_index']];cx0=math.floor(b[0])-x0;cx1=math.ceil(b[2])-x0;cy0=math.floor(b[1])-y0;cy1=math.ceil(b[3])-y0
 xx=np.arange(w,dtype=np.float64);yy=np.arange(h,dtype=np.float64);wx=np.ones(w);wy=np.ones(h)
 if cx0:wx=np.minimum(wx,xx/cx0)
 if w-cx1:wx=np.minimum(wx,(w-1-xx)/(w-cx1))
 if cy0:wy=np.minimum(wy,yy/cy0)
 if h-cy1:wy=np.minimum(wy,(h-1-yy)/(h-cy1))
 alpha=np.clip(wy[:,None]*wx[None,:],0,1)[:,:,None];result=base.copy();result[py:qy,px:qx]=np.clip(np.rint(patch.astype(float)*alpha+base[py:qy,px:qx].astype(float)*(1-alpha)),0,255).astype(np.uint8)
 assert np.array_equal(result[py+cy0:py+cy1,px+cx0:px+cx1],source[y0+cy0:y0+cy1,x0+cx0:x0+cx1]),'Target pixels changed'
 for v in anchor['boxes']:
  a,c,d,e=math.floor(v[0]),math.floor(v[1]),math.ceil(v[2]),math.ceil(v[3]);assert np.array_equal(base[c:e,a:d],result[c:e,a:d]),'Original annotated target occluded'
 shift=[px-x0,py-y0];added=[b[0]+shift[0],b[1]+shift[1],b[2]+shift[0],b[3]+shift[1]];boxes=anchor['boxes']+[added];assert boxes==recipe['boxes']
 assert not any(overlap(recipe['paste_rect'],v,8) for v in anchor['boxes'])
 assert all((x-220)**2+(y-220)**2<=213**2 for x in [px,qx-1] for y in [py,qy-1])
 pixels=array_sha(result)
 if 'pixels_sha256' in recipe:assert pixels==recipe['pixels_sha256']
 return Image.fromarray(result),{'width':440,'height':440,'boxes':boxes},pixels

def make_recipe(anchor,records,fold,step,slot):
 rng=random.Random(20261023+fold*100000+step*10+slot);eligible=[t for t in eligible_sources(records) if t[0]['id']!=anchor['id']];rng.shuffle(eligible)
 for donor,j,crop in eligible:
  w,h=crop[2]-crop[0],crop[3]-crop[1]
  if w>=425 or h>=425:continue
  for attempt in range(256):
   px=rng.randrange(4,440-w-3);py=rng.randrange(4,440-h-3);rect=[px,py,px+w,py+h]
   if not all((x-220)**2+(y-220)**2<=213**2 for x in [px,px+w-1] for y in [py,py+h-1]):continue
   if any(overlap(rect,v,8) for v in anchor['boxes']):continue
   b=donor['boxes'][j];dx,dy=px-crop[0],py-crop[1];added=[b[0]+dx,b[1]+dy,b[2]+dx,b[3]+dy]
   return {'id':str(fold)+'_'+str(step)+'_'+str(slot),'fold':fold,'step':step,'slot':slot,'anchor_id':anchor['id'],'anchor_group':anchor['group_id'],'anchor_sha256':anchor['sha256'],'donor_id':donor['id'],'donor_group':donor['group_id'],'donor_sha256':donor['sha256'],'donor_gt_index':j,'source_crop':crop,'paste_rect':rect,'boxes':anchor['boxes']+[added],'added_target':added,'augmentation':'one box region with unchanged target pixels and feathered context; training only'}
 raise RuntimeError('No valid fixed-rule paste position')

def original_metadata(proc,r):
 e=prepare_record(proc,r,True);return {'id':r['id'],'input_sha256':e['input_sha256'],'target':e['target'],'answer_len':e['answer_len'],'grid':e['grid'],'boundary_events':e['boundary_events']}

def prepare_dataset():
 from transformers import AutoProcessor
 proc=AutoProcessor.from_pretrained(P['model_path'],min_pixels=P['input']['min_pixels'],max_pixels=P['input']['max_pixels'],local_files_only=True)
 proc.image_processor.min_pixels=P['input']['min_pixels'];proc.image_processor.max_pixels=P['input']['max_pixels'];proc.image_processor.size={'shortest_edge':P['input']['min_pixels'],'longest_edge':P['input']['max_pixels']}
 legacy=read(ROOT/'data/legacy39.json')['records'];byid={r['id']:r for r in legacy};old={r['id']:r for r in read(Path(P['reference_root'])/'review/all39_cpu_input_precheck.json')['records']};original=[]
 for r in legacy:
  e=original_metadata(proc,r);assert e['input_sha256']==old[r['id']]['input_sha256'] and e['target']==old[r['id']]['target'];original.append(e)
 dump(ROOT/'data/original_input_manifest.json',{'records':original,'no_optimizer_updates':True});counts={r['id']:len(r['boxes']) for r in legacy};recipes=[];stats=[]
 for fold in range(3):
  records=read(ROOT/('data/train_fold_'+str(fold)+'.json'))['records'];held={r['group_id'] for r in read(ROOT/('data/eval_fold_'+str(fold)+'.json'))['records']};assert all(r['group_id'] not in held for r in records)
  plan=read(ROOT/('data/plan_fold_'+str(fold)+'.json'))['ids_by_update'];assert plan==plans(fold,records);rr=[]
  for step,ids in enumerate(plan,1):
   for slot in [2,3]:
    recipe=make_recipe(byid[ids[slot]],records,fold,step,slot);assert recipe['anchor_group'] not in held and recipe['donor_group'] not in held
    im,meta,pixels=render(recipe,byid);recipe['pixels_sha256']=pixels;e=prepare(proc,im,meta);recipe.update(input_sha256=e['input_sha256'],target=e['target'],answer_len=e['answer_len'],boundary_events=e['boundary_events']);rr.append(recipe)
  assert len(rr)==120;dump(ROOT/('data/recipes_fold_'+str(fold)+'.json'),{'records':rr});recipes.extend(rr)
  for arm in P['arms']:
   continues=sum(counts[ident]-1 for ids in plan for ident in ids)+(120 if arm=='boundary_paste' else 0);stops=240
   stats.append({'arm':arm,'fold':fold,'images_in_fixed_plan':240,'continue_events':continues,'stop_events':stops,'coefficients':{'continue':0.5*240/continues,'stop':0.5}})
 dump(ROOT/'data/boundary_coefficients.json',{'records':stats,'derived_only_from_fixed_training_plan':True})
 # Select eight QA pairs by metadata, without any learned scores.
 selected=[]
 for fold,minimum in [(0,2),(1,2),(2,2),(0,1),(0,1),(1,1),(1,1),(2,1)]:
  candidate=next(r for r in recipes if r['fold']==fold and counts[r['anchor_id']]>=minimum and r['id'] not in [v['id'] for v in selected]);selected.append(candidate)
 font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14) if False else None
 for r in selected:
  anchor=byid[r['anchor_id']];im,meta,_=render(r,byid);base=Image.open(anchor['path']).convert('RGB');canvas=Image.new('RGB',(880,480),(15,15,15));canvas.paste(base,(0,30));canvas.paste(im,(440,30));d=ImageDraw.Draw(canvas)
  d.text((8,7),'Original training image: green provided boxes',fill='white');d.text((448,7),'Derived training image: orange added target',fill='white')
  for b in anchor['boxes']:
   for x in [0,440]:d.rectangle([x+b[0],30+b[1],x+b[2],30+b[3]],outline='lime',width=1)
  b=r['added_target'];d.rectangle([440+b[0],30+b[1],440+b[2],30+b[3]],outline='orange',width=2);d.text((8,465),'Fold '+str(r['fold'])+'; original '+str(len(anchor['boxes']))+' targets; derived '+str(len(meta['boxes']))+'; '+Path(anchor['path']).name,fill='white')
  path=ROOT/('review/augmentation_'+r['id']+'.png');canvas.save(path);r['qa_path']=str(path)
 dump(ROOT/'review/augmentation_QA_selection.json',{'records':[{'id':r['id'],'path':r['qa_path'],'sha256':sha(r['qa_path'])} for r in selected],'actual_visual_review_pending':True})
 dump(ROOT/'review/CPU_precheck.json',{'state':'all_original39_and_derived360_inputs_boundaries_pixels_labels_pass','original_images':39,'derived_images':360,'source_gt_pixel_exact':True,'base_gt_pixels_not_occluded':True,'date_groups_excluded':True,'max_answer_tokens':max(r['answer_len'] for r in recipes),'formal_optimizer_updates':0,'generation_calls':0,'boundary_stats':stats});print(json.dumps({'state':'CPU_precheck_pass','original':39,'derived':360,'max_answer_tokens':max(r['answer_len'] for r in recipes),'boundary_stats':stats},ensure_ascii=True),flush=True)
if __name__=='__main__':prepare_dataset()
