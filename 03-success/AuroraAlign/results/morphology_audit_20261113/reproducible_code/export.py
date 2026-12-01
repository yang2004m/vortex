import csv,json,collections,argparse,hashlib,re
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw
from infer import OUT,validate
def write(path,rows):
 if not rows:return
 with path.open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def records(phase):
 regions=json.loads((OUT/'regions.json').read_text(encoding='utf-8'));pilots=set(json.loads((OUT/'pilot_ids.json').read_text(encoding='utf-8')))
 return [r for r in regions if phase!='pilot'or r['region_id']in pilots]
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','batch'],default='pilot');arg=p.parse_args();dest=OUT/'pilot'if arg.phase=='pilot'else OUT;dest.mkdir(exist_ok=True)
 rows=[];priority=[];stability=[];invalid=[]
 for r in records(arg.phase):
  rid=r['region_id'];path=OUT/'raw'/f'{rid}_0.json'
  if not path.exists():invalid.append(rid);continue
  raw=json.loads(path.read_text(encoding='utf-8'));a=raw['annotation'];reasons=[]
  if a is None:invalid.append(rid);continue
  validate(a)
  if raw.get('schema_retry'):reasons.append('schema_retry')
  if raw.get('schema_fallback'):reasons.append('schema_failure_quarantined_unknown')
  if a['contrast']=='low'or r['low_contrast']:reasons.append('low_contrast')
  if r['small_target']:reasons.append('small_target')
  if r['context_clipped']:reasons.append('context_clipped')
  if a['context_needed']:reasons.append('needs_context')
  if 'uncertain'in a['morphology_labels']or a['winding_evidence']=='uncertain':reasons.append('uncertain_shape')
  if a['confidence']<.7:reasons.append('low_subjective_confidence')
  if re.search(r'\b(rotat\w*|moving|moves|drift\w*|propagat\w*|velocity|clockwise|counterclockwise|current|kilometers?)\b',a['visual_evidence'],re.I):reasons.append('possible_nonstatic_or_physical_claim')
  if 'spiral'in a['morphology_labels']and a['features']['local_center']!='yes':reasons.append('spiral_center_unconfirmed')
  if 'curl'in a['morphology_labels']and a['features']['returning_tip']=='no':reasons.append('curl_returning_tip_conflict')
  if 'spiral'in a['morphology_labels']and(a['winding_evidence']!='clear'or a['features']['local_center']=='no'):reasons.append('spiral_winding_conflict')
  if 'curl'in a['morphology_labels']and a['winding_evidence']=='absent':reasons.append('curl_winding_conflict')
  repeat=OUT/'raw'/f'{rid}_1.json';same=None
  if repeat.exists():
   ar=json.loads(repeat.read_text(encoding='utf-8'))['annotation']
   if ar:
    same=set(a['morphology_labels'])==set(ar['morphology_labels'])and all(a[k]==ar[k]for k in ['winding_evidence','arc_continuity'])
    j=len(set(a['morphology_labels'])&set(ar['morphology_labels']))/len(set(a['morphology_labels'])|set(ar['morphology_labels']))
    feature_agreement=sum(a['features'][k]==ar['features'][k]for k in a['features'])/len(a['features'])
    stability.append(dict(region_id=rid,core_exact_agreement=same,label_jaccard=j,feature_agreement=feature_agreement,contrast_agreement=a['contrast']==ar['contrast'],context_agreement=a['context_needed']==ar['context_needed'],primary_labels=json.dumps(a['morphology_labels']),repeat_labels=json.dumps(ar['morphology_labels']),primary_winding=a['winding_evidence'],repeat_winding=ar['winding_evidence']))
    if not same:reasons.append('repeat_disagreement')
    if feature_agreement<1:reasons.append('repeat_feature_disagreement')
   else:reasons.append('repeat_parse_failure')
  ann=dict(region_id=rid,image_id=r['image_id'],original_filename=r['original_filename'],original_image=r['original_image'],source_origin=r['source_origin'],box_xyxy=r['box_xyxy'],context_xyxy=r['context_xyxy'],**a,review_status='needs_review'if reasons else'auto_unverified',review_reasons=reasons,model='local_Qwen3-VL-4B_NF4',annotation_origin='pipeline_abstention_after_schema_failure'if raw.get('schema_fallback')else'visual_model_response',repeat_stable=same,schema_retry=raw.get('schema_retry',False),schema_fallback=raw.get('schema_fallback',False),expert_verified=False,eligible_for_supervised_training=False,target_path=r['target_path'],context_path=r['context_path'],image_sha256=r['image_sha256'])
  rows.append(ann);priority.append(dict(region_id=rid,image_id=r['image_id'],priority_score=len(reasons)*10+(20 if a['winding_evidence']=='partial'else 0),review_status=ann['review_status'],reasons=';'.join(reasons),morphology_labels=';'.join(a['morphology_labels']),winding_evidence=a['winding_evidence'],confidence=a['confidence'],source_origin=r['source_origin'],expert_morphology='',expert_compatibility='',expert_name='',expert_approved=False))
 with(dest/'morphology_annotations.jsonl').open('w',encoding='utf-8')as f:
  for a in rows:f.write(json.dumps(a,ensure_ascii=False)+'\n')
 flat=[{k:json.dumps(v,ensure_ascii=False)if isinstance(v,(list,dict))else v for k,v in a.items()}for a in rows]
 write(dest/'morphology_annotations.csv',flat);priority.sort(key=lambda x:(-x['priority_score'],x['region_id']));write(dest/'review_priority.csv',priority);write(dest/'repeat_stability.csv',stability)
 sheets=dest/'morphology_contact_sheets';sheets.mkdir(exist_ok=True);index={r['region_id']:r for r in records(arg.phase)};arows={a['region_id']:a for a in rows}
 for page in range((len(priority)+7)//8):
  canvas=Image.new('RGB',(1100,8*180),'#eeeeee');draw=ImageDraw.Draw(canvas)
  for k,row in enumerate(priority[page*8:(page+1)*8]):
   r=index[row['region_id']];a=arows[row['region_id']]
   for col,key in enumerate(['full_boxed_path','target_path','context_path']):
    with Image.open(r[key])as im:thumb=ImageOps.contain(im.convert('RGB'),(230,150));canvas.paste(thumb,(col*240,k*180))
   y=k*180;draw.text((730,y+5),r['region_id'],fill='black');draw.text((730,y+25),','.join(a['morphology_labels']),fill='black');draw.text((730,y+45),'winding: '+a['winding_evidence'],fill='black');draw.text((730,y+65),a['review_status'],fill='black');draw.text((730,y+85),'repeat: '+str(a['repeat_stable']),fill='black');draw.text((4,y+155),'Full with box                 Target crop                    Context 1.5x',fill='black')
  canvas.save(sheets/f'review_{page+1:03d}.jpg')
 stats=dict(expected=len(records(arg.phase)),valid=len(rows),invalid_or_missing=invalid,clear_spiral=sum('spiral'in a['morphology_labels']and a['winding_evidence']=='clear'for a in rows),label_counts=dict(collections.Counter(t for a in rows for t in a['morphology_labels'])),context_needed=sum(a['context_needed']for a in rows),needs_review=sum(a['review_status']=='needs_review'for a in rows),repeat_count=len(stability),repeat_core_agreement=sum(a['core_exact_agreement']for a in stability)/len(stability)if stability else None,source_hashes_unchanged=all(hashlib.sha256(Path(r['original_image']).read_bytes()).hexdigest()==r['image_sha256']for r in records(arg.phase)))
 stats['schema_failure_unknown_abstentions']=sum(a['schema_fallback']for a in rows)
 stats['schema_valid_model_annotations']=len(rows)-stats['schema_failure_unknown_abstentions']
 (dest/'annotation_stats.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')
 if arg.phase=='pilot':
  previous=json.loads((OUT/'pilot_gate.json').read_text(encoding='utf-8'))if(OUT/'pilot_gate.json').exists()else{}
  gate=dict(previous,proceed=len(rows)==20 and len(stability)==20 and stats['repeat_core_agreement']>=.5,criteria='20 valid primary and repeat responses; core exact agreement >= 0.5 as an engineering stability screen, not scientific accuracy; inspect contact sheets before batch',stats=stats,visual_review_completed=previous.get('visual_review_completed',False))
  (OUT/'pilot_gate.json').write_text(json.dumps(gate,indent=2),encoding='utf-8')
 print(json.dumps(stats),flush=True)
if __name__=='__main__':main()
