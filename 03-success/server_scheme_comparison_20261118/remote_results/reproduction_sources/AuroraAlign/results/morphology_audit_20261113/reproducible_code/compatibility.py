"""Conservative compositional compatibility, NOT a second visual-model judgment or GT.
Every text has a hand-specified condition set. Unmeasured conditions remain unknown.
"""
import csv,json,argparse,collections
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'results/morphology_audit_20261113'
# Each atom is required by the actual English sentence; ! denotes a visible negative condition.
# Modifiers absent from the model's observation schema deliberately remain unknown.
V01={
1:'spiral local_center winding !open_curve',2:'spiral local_center winding inward_bend continuous',3:'spiral winding attached_arc elongated',4:'spiral multiple_centers !parallel_arcs',5:'spiral winding inner_outer_connection',6:'spiral winding local_center diffuse',7:'spiral winding inward_bend',8:'spiral winding terminal attached_arc',9:'spiral inner_outer_connection local_center continuous',10:'spiral winding elongated',
11:'curl returning_tip attached_arc elongated',12:'curl hook compact localized',13:'curl multiple_curls simple_intervals',14:'hook returning_tip curl',15:'curl attached_arc continuous',16:'curl inward_bend boundary localized',17:'curl multiple_arcs boundary',18:'curl returning_tip attached_arc elongated',19:'curl brightness_variation boundary',20:'hook returning_tip localized',
21:'fold !spiral',22:'__nonvisual__',23:'fold elongated outline_reversal',24:'fold multiple_folds !spiral',25:'fold overlapping occluded',26:'fold broad_protrusion attached_arc',27:'__nonvisual__',28:'fold smooth_arc !spiral',29:'fold occluded inner_bend',30:'__nonvisual__',
31:'smooth_arc continuous single_arc',32:'smooth_arc continuous open_curve !winding',33:'narrow_band uniform_outline !returning_tip',34:'smooth_arc sharp_edges elongated',35:'smooth_arc widening continuous open_curve',36:'smooth_arc brightness_variation continuous',37:'smooth_arc two_edges aligned_edges',38:'smooth_arc truncated open_curve !returning_tip',39:'smooth_arc dark_background !fold',40:'broad_arc smooth_arc two_edges open_curve',
41:'parallel_arcs dark_gaps smooth_arc',42:'two_arcs similar_curvature separated',43:'multiple_arcs smooth_arc open_curve !winding',44:'multiple_arcs brightness_variation layered smooth_arc',45:'multiple_arcs narrow_band broad_arc dark_gaps !returning_tip',46:'multiple_arcs diffuse smooth_arc',47:'multiple_arcs varying_spacing smooth_arc separated',48:'two_arcs converging separate_paths !spiral',49:'multiple_arcs smooth_arc scene_visible !winding',50:'multiple_arcs similar_curvature layered continuous',
51:'diffuse large_patch fuzzy_edges !narrow_band',52:'diffuse brightness_gradient weak_structure !winding',53:'diffuse multiple_patches irregular_edges !narrow_band',54:'diffuse brightness_gradient !spiral',55:'diffuse broad_patch fuzzy_edges !returning_tip',56:'diffuse uneven_brightness !spiral',57:'diffuse irregular_edges !narrow_band',58:'diffuse brighter_patches !winding',59:'diffuse fuzzy_edges !fold',60:'diffuse weak_structure fuzzy_edges !sharp_edges',
61:'bend open_curve !returning_tip !local_center',62:'wave open_curve',63:'crossing separate_paths !winding',64:'crossing separate_paths open_curve',65:'brightness_variation smooth_arc open_curve',66:'bend near_frame_edge open_curve !returning_tip',67:'open_u open_curve separated_ends !winding',68:'wave !curl open_curve',69:'bend angular open_curve !winding',70:'crossing brighter_patches open_curve !spiral',
71:'spiral winding attached_arc !simple_elongated',72:'spiral winding local_center',73:'curl attached_arc localized elongated',74:'curl multiple_arcs boundary',75:'__nonvisual__',76:'elongated sharp_edges band',77:'multiple_arcs sharp_edges',78:'diffuse large_patch fuzzy_edges',79:'diffuse structured_patchy_or_stripy',80:'diffuse broad_patch fuzzy_edges'
}
V02={
'P01':'spiral local_center winding localized','P02':'spiral inner_outer_connection','P03':'winding attached_arc continuous','P04':'spiral terminal returning_tip','P05':'spiral multiple_centers separate_paths','P06':'winding diffuse localized','P07':'curl returning_tip attached_arc','P08':'hook returning_tip continuous','P09':'multiple_curls simple_intervals','P10':'curl multiple_arcs boundary','P11':'curl continuous attached_arc','P12':'winding brightness_variation continuous',
'H01':'bend open_curve separated_ends !returning_tip','H02':'wave open_curve !curl !returning_tip','H03':'crossing separate_paths open_curve','H04':'crossing separate_paths !winding','H05':'brightness_variation smooth_arc open_curve','H06':'open_u separated_ends !winding','H07':'angular elongated open_curve','H08':'bend near_frame_edge open_curve !winding',
'B01':'winding attached_arc elongated','B02':'winding dark_interior','B03':'winding unrelated_neighbors','B04':'winding truncated','C01':'smooth_arc elongated','C02':'parallel_arcs multiple_arcs','C03':'diffuse fuzzy_edges broad_patch','C04':'diffuse structured_patchy_or_stripy','U01':'fold !local_center','U02':'occluded attached_arc hook','U03':'unresolved','U04':'truncated context_missing'}
def banks():
 texts=[]
 for bank,path in [('v0.1',Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_morphology_kb/aurora_embedding_texts.csv')),('v0.2',Path('/root/autodl-tmp/qwen/scheme_comparison_20261118/workspace/aurora_vortex_grounding_kb_v0.2/embedding_visual_descriptions.csv'))]:
  with path.open(encoding='utf-8-sig')as stream:entries=list(csv.DictReader(stream))
  for t in entries:
   atoms=V01[int(t['text_id'][1:])]if bank=='v0.1'else V02[t['node_id']]
   texts.append(dict(bank=bank,text_id=t['text_id'],description=t['description'],required_conditions=atoms.split()))
 assert len(texts)==112
 return texts
def observed(a):
 f=dict(a['features']);labs=set(a['morphology_labels']);w=a['winding_evidence'];f['winding']='yes'if w=='clear'else('no'if w=='absent'else'unknown')
 for label in ['spiral','curl','hook','bend','fold','crossing','diffuse']:
  f[label]='yes'if label in labs else('no'if label in ['spiral','curl']and w=='absent'else'unknown')
 f['continuous']='yes'if a['arc_continuity']=='continuous'else('no'if a['arc_continuity']=='fragmented'else'unknown')
 # Do not silently turn parallel arcs into multiple independently traceable arcs, nor bend into smoothness.
 if f.get('parallel_arcs')=='yes':f['multiple_arcs']='yes'
 if f.get('truncated')=='yes':f['near_frame_edge']='yes'
 if 'uncertain'in labs and a['confidence']<.6:f['unresolved']='yes'
 return f
def judge(a,t):
 if '__nonvisual__'in t['required_conditions']:return 'unknown',{'__nonvisual__':'unknown'},'Contains an annotation/label decision rather than solely observable morphology.'
 f=observed(a);values={}
 for atom in t['required_conditions']:
  key=atom.lstrip('!');v=f.get(key,'unknown')
  if atom.startswith('!')and v!='unknown':v='no'if v=='yes'else'yes'
  values[atom]=v
 if a['review_status']=='needs_review'and (any(k in a['review_reasons']for k in ['repeat_disagreement','repeat_feature_disagreement','possible_nonstatic_or_physical_claim','spiral_winding_conflict','spiral_center_unconfirmed','curl_winding_conflict','curl_returning_tip_conflict'])or a['contrast']=='low'or a['winding_evidence']=='uncertain'):
  return 'unknown',values,'Low visibility, uncertain winding, or repeated-run disagreement prevents a reliable compositional judgment.'
 if 'no'in values.values():status='mismatch'
 elif all(v=='yes'for v in values.values()):status='match'
 elif 'yes'in values.values():status='partial'
 else:status='unknown'
 return status,values,'; '.join(k+'='+v for k,v in values.items())
def main():
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['pilot','batch'],default='pilot');args=p.parse_args();dest=OUT/'pilot'if args.phase=='pilot'else OUT
 ann=[json.loads(s)for s in(dest/'morphology_annotations.jsonl').read_text(encoding='utf-8').splitlines()];texts=banks();summary=collections.defaultdict(collections.Counter);matches=[]
 with(dest/'image_text_compatibility.csv').open('w',encoding='utf-8-sig',newline='')as f:
  fields=['region_id','image_id','text_bank','text_id','compatibility','reason','condition_results','visual_evidence','method','expert_verified','eligible_for_supervised_training'];wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
  for a in ann:
   for t in texts:
    status,values,reason=judge(a,t);summary[(t['bank'],t['text_id'])][status]+=1
    row=dict(region_id=a['region_id'],image_id=a['image_id'],text_bank=t['bank'],text_id=t['text_id'],compatibility=status,reason=reason,condition_results=json.dumps(values),visual_evidence=a['visual_evidence'],method='compositional_rules_on_blind_VLM_observations',expert_verified=False,eligible_for_supervised_training=False);wr.writerow(row)
    if status=='match':matches.append(dict(**row,annotation_review_status=a['review_status'],annotation_review_reasons=a['review_reasons'],pair_status='unverified_match_candidate_for_expert_review'))
 with(dest/'text_compatibility_summary.csv').open('w',encoding='utf-8-sig',newline='')as f:
  fields=['text_bank','text_id','description','match','partial','mismatch','unknown','mismatch_rate','unmeasured_conditions'];wr=csv.DictWriter(f,fieldnames=fields);wr.writeheader()
  for t in texts:
   c=summary[(t['bank'],t['text_id'])];measured={'winding','spiral','curl','hook','bend','fold','crossing','diffuse','continuous','multiple_arcs','near_frame_edge','unresolved'}|set(ann[0]['features'])if ann else set()
   wr.writerow(dict(text_bank=t['bank'],text_id=t['text_id'],description=t['description'],**{k:c[k]for k in ['match','partial','mismatch','unknown']},mismatch_rate=c['mismatch']/len(ann)if ann else 0,unmeasured_conditions=';'.join(k for k in t['required_conditions']if k.lstrip('!')not in measured)))
 (dest/'text_condition_spec.json').write_text(json.dumps(texts,ensure_ascii=False,indent=2),encoding='utf-8')
 (dest/'candidate_pairs_for_expert_review.json').write_text(json.dumps(matches,ensure_ascii=False,indent=2),encoding='utf-8')
 print('Wrote',len(ann)*len(texts),'automatic non-GT pairs;',len(matches),'match candidates, none expert-approved',flush=True)
if __name__=='__main__':main()
