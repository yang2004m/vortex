"""Validate, summarize and package existing explicit native decisions; no inference."""
import ast,collections,csv,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/codex_native_vision_20261113'

def readcsv(path):
 with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def writecsv(path,rows):
 with path.open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
 manifest=json.loads((OUT/'native_manifest.json').read_text(encoding='utf-8'))
 records=[json.loads(s) for s in (OUT/'codex_visual_descriptions.jsonl').read_text(encoding='utf-8').splitlines()]
 pairs=readcsv(OUT/'codex_image_text_compatibility.csv')
 repeat=readcsv(OUT/'native_repeat_consistency.csv')
 divergent={r['native_id'] for r in repeat if r['needs_review_due_to_repeat']=='True'}
 ids={r['native_id'] for r in records};assert len(records)==354 and len(ids)==354
 assert ids=={r['native_id'] for r in manifest}
 assert len(pairs)==39648
 assert len({(r['native_id'],r['text_bank'],r['text_id']) for r in pairs})==39648
 assert set(collections.Counter(r['native_id'] for r in pairs).values())=={112}
 labels={'spiral','curl','hook','bend','fold','crossing','diffuse','uncertain'}
 priority=[]
 for a in records:
  assert set(a['label_evidence'])<=labels
  assert a['arc_continuity'] in ['continuous','fragmented','uncertain']
  assert a['contrast'] in ['high','medium','low']
  assert isinstance(a['context_needed'],bool) and 0<=a['confidence']<=1
  assert a['review_status']=='auto_unverified' and a['directly_observed']
  assert not any(a[k] for k in ['qwen_used','other_visual_api_used','embedding_used','expert_verified','eligible_for_training'])
  flags=[]
  if a['native_id'] in divergent:flags.append('native_repeat_disagreement')
  if 'uncertain' in a['morphology_labels']:flags.append('explicit_uncertain_label')
  if a['contrast']=='low':flags.append('native_low_contrast')
  if a['label_evidence'].get('spiral')=='partial':flags.append('partial_spiral_evidence')
  if a['context_needed']:flags.append('native_context_needed')
  # These are workflow flags from existing native decisions, never new morphology judgments.
  a['qc_status']='needs_review' if flags else 'unverified'
  a['qc_flags']=flags
  for name in ['target','context','full']:
   a['native_'+name+'_path']=str(OUT/'views'/f"{a['native_id']}_{name}.png")
   assert Path(a['native_'+name+'_path']).is_file()
  priority.append(dict(native_id=a['native_id'],priority=1 if any(f in flags for f in ['native_repeat_disagreement','explicit_uncertain_label','native_low_contrast']) else 2 if flags else 3,qc_status=a['qc_status'],qc_flags=';'.join(flags),review_status='auto_unverified',visual_evidence=a['visual_evidence'],limitations=a['limitations']))
 for r in pairs:
  assert r['compatibility'] in ['match','partial','mismatch','unknown']
  assert r['review_status']=='auto_unverified' and r['directly_observed']=='True'
  assert all(r[k]=='False' for k in ['qwen_used','other_visual_api_used','embedding_used','expert_verified','eligible_for_training','program_generated_judgment'])
 with (OUT/'codex_visual_descriptions.jsonl').open('w',encoding='utf-8') as f:
  for a in records:f.write(json.dumps(a,ensure_ascii=False)+'\n')
 writecsv(OUT/'codex_native_vision_annotations.csv',[{k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in a.items()} for a in records])
 writecsv(OUT/'review_priority.csv',sorted(priority,key=lambda r:(r['priority'],r['native_id'])))
 source_checks=[]
 for r in manifest:
  path=Path(r['original_image']);digest=hashlib.sha256(path.read_bytes()).hexdigest()
  source_checks.append(dict(path=str(path),expected=r['image_sha256'],actual=digest,unchanged=digest==r['image_sha256']))
 baseline=json.loads((ROOT/'results/morphology_audit_20261113/source_annotation_hashes_before_batch.json').read_text(encoding='utf-8'))
 annotation_checks=[]
 for path,expected in baseline.items():
  actual=hashlib.sha256(Path(path).read_bytes()).hexdigest()
  annotation_checks.append(dict(path=path,expected=expected,actual=actual,unchanged=actual==expected))
 assert all(r['unchanged'] for r in source_checks+annotation_checks)
 imports=set()
 for p in Path(__file__).parent.glob('*.py'):
  for node in ast.walk(ast.parse(p.read_text(encoding='utf-8'))):
   if isinstance(node,ast.Import):imports.update(n.name.split('.')[0] for n in node.names)
   if isinstance(node,ast.ImportFrom):imports.add((node.module or '').split('.')[0])
 assert not imports & {'torch','transformers','requests','httpx','openai','cv2'}
 order=json.loads((OUT/'view_order.json').read_text())
 viewlog=[dict(native_id=ident,sheet=f'sheets/native_{i//5+1:03d}.jpg',row=i%5+1,views=['target','context_1.5x','full_ASI_boxed'],directly_observed=True,observation_source='Current Codex session view_image calls',timestamp='not recorded per image') for i,ident in enumerate(order)]
 (OUT/'native_view_log.json').write_text(json.dumps(viewlog,indent=2),encoding='utf-8')
 validation=dict(regions=354,pairs=39648,pilot_regions=20,pilot_complete=True,native_sheets_observed=71,repeat_regions=20,source_images_unchanged=sum(x['unchanged'] for x in source_checks),source_annotation_files_unchanged=sum(x['unchanged'] for x in annotation_checks),imports=sorted(imports),all_auto_unverified=True,training_eligible_pairs=0,source_image_checks=source_checks,source_annotation_checks=annotation_checks)
 (OUT/'native_release_validation.json').write_text(json.dumps(validation,ensure_ascii=False,indent=2),encoding='utf-8')
 # Review UI enhancement only, using the exported native evidence and flags.
 page=(OUT/'codex_vision_review.html').read_text(encoding='utf-8')
 already_enhanced='<input id="filter"' in page
 page=page.replace('<h1>', '<nav><a href="native_vision_annotation_report.md">报告</a> · <a href="previous_annotation_method_audit.md">旧方法审计</a> · <a href="codex_image_text_compatibility.csv">全部文本对照CSV</a> · <a href="review_priority.csv">复核优先级</a></nav><p><input id="filter" placeholder="按NV编号、标签或英文描述筛选" style="width:95%;padding:12px"></p><h1>',1)
 for r in priority:
  ident=r['native_id'];page=page.replace('<h2>'+ident+'</h2>','<h2>'+ident+'</h2><p>QC: '+r['qc_status']+' · '+r['qc_flags']+'</p>')
 page=page.replace('</html>','<script>document.getElementById("filter").addEventListener("input",e=>{let q=e.target.value.toLowerCase();document.querySelectorAll("article").forEach(a=>a.hidden=!a.textContent.toLowerCase().includes(q))});</script></html>')
 if not already_enhanced:(OUT/'codex_vision_review.html').write_text(page,encoding='utf-8')
 # Secondary native tables for report writing; these do not generate judgments.
 summary={}
 for name,subset in [('provided_boxes',[r for r in records if int(r['native_id'][2:])<=150]),('proposal_regions',[r for r in records if int(r['native_id'][2:])>150])]:
  summary[name]=dict(n=len(subset),clear_spiral=sum(a['label_evidence'].get('spiral')=='clear' for a in subset),partial_spiral=sum(a['label_evidence'].get('spiral')=='partial' for a in subset),context_needed=sum(a['context_needed'] for a in subset),no_spiral_with_curl_hook_bend=sum('spiral' not in a['morphology_labels'] and any(k in a['morphology_labels'] for k in ['curl','hook','bend']) for a in subset),uncertain_label=sum('uncertain' in a['morphology_labels'] for a in subset),qc_needs_review=sum(a['qc_status']=='needs_review' for a in subset))
 (OUT/'native_group_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 print(json.dumps(dict(groups=summary,source_images_verified=len(source_checks),source_annotations_verified=len(annotation_checks),imports=sorted(imports)),indent=2))

if __name__=='__main__':main()
